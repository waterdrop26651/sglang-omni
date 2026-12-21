# SPDX-License-Identifier: Apache-2.0
"""Coalesce NexTick decisions into spoken units and decode S3 codes for streaming token2wav."""

from __future__ import annotations

import logging
import math
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import Tensor, nn
from transformers import (
    AutoTokenizer,
    DynamicCache,
    LlamaConfig,
    LlamaModel,
    PreTrainedTokenizerBase,
)

from sglang_omni.models.nextick.bundle import NexTickBundle, NexTickTokenIds
from sglang_omni.models.nextick.config import (
    DEFAULT_MAX_SESSIONS,
    NexTickTalkerSettings,
)
from sglang_omni.models.nextick.decision import (
    EVENT_ARRIVAL_TOLERANCE,
    speech_frame_flags,
)
from sglang_omni.models.nextick.lazy_aut import SAMPLE_RATE, LazyAuTEncoder
from sglang_omni.models.nextick.talker_graph import (
    BatchedTalkerPool,
    BatchedUnitRequest,
    StaticTalkerCache,
)
from sglang_omni.models.nextick.talker_spec import NexTickTalkerSpec
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import ResourceUsage, SessionIdentity, TimedChunk
from sglang_omni.scheduling.session import (
    BatchedSessionHooks,
    SessionAppend,
    SessionScheduler,
)
from sglang_omni.utils.device import resolve_concrete_device

logger = logging.getLogger(__name__)
DEFAULT_TALKER_SETTINGS = NexTickTalkerSettings()
CLAUSE_ENDINGS = ".,!?;:。，！？；：\n"
PCM16_SCALE = 32768.0


@dataclass(kw_only=True)
class TurnState:
    past: DynamicCache = field(default_factory=DynamicCache)
    cache: StaticTalkerCache | None = None
    slot: int | None = None
    position: int = 0
    codes: int = 0
    units: int = 0

    def advance(self, input_tokens: int, codes: int) -> None:
        self.position += input_tokens + codes
        self.codes += codes
        self.units += 1


class UserAudioProjector(nn.Module):
    def __init__(self, condition_dim: int, hidden_size: int) -> None:
        super().__init__()
        self.linear1: nn.Linear = nn.Linear(condition_dim, hidden_size)
        self.linear2: nn.Linear = nn.Linear(hidden_size, hidden_size)

    def forward(self, features: Tensor) -> Tensor:
        return self.linear2(F.relu(self.linear1(features)))


class TalkerDecoder(nn.Module):
    """MiniCPM-o TTS decoder with the user-audio projection and a folded S3 head."""

    audio_slot: Tensor
    audio_bos: Tensor

    def __init__(
        self,
        spec: NexTickTalkerSpec,
        weights: str | Path,
        device: str | torch.device,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        spec.validate()
        self.spec: NexTickTalkerSpec = spec
        config = LlamaConfig(
            vocab_size=1,
            hidden_size=spec.hidden_size,
            intermediate_size=spec.intermediate_size,
            num_attention_heads=spec.num_attention_heads,
            num_hidden_layers=spec.num_hidden_layers,
            num_key_value_heads=spec.num_key_value_heads,
            max_position_embeddings=spec.max_position_embeddings,
            attn_implementation="sdpa",
        )
        self.model: LlamaModel = LlamaModel(config)
        # The decoder always receives inputs_embeds from the two checkpoint tables.
        self.model.embed_tokens = None
        self.emb_text: nn.Embedding = nn.Embedding(
            spec.num_text_tokens, spec.hidden_size, device="meta"
        )
        self.emb_code: nn.Embedding = nn.Embedding(
            spec.num_audio_tokens, spec.hidden_size
        )
        self.head_code: nn.Linear = nn.Linear(
            spec.hidden_size, spec.num_audio_tokens, bias=False
        )
        self.projector: UserAudioProjector = UserAudioProjector(
            spec.condition_dim, spec.hidden_size
        )
        self.load_weights(weights)
        self.to(device=device, dtype=dtype).eval().requires_grad_(False)
        self.register_buffer(
            "audio_slot", self.emb_text.weight[spec.audio_slot_id], persistent=False
        )
        self.register_buffer(
            "audio_bos", self.emb_text.weight[spec.audio_bos_id], persistent=False
        )

    def load_weights(self, path: str | Path) -> None:
        state: dict[str, Tensor] = {}
        with safe_open(path, framework="pt") as checkpoint:
            for key in checkpoint.keys():
                if (
                    not key.startswith("tts.")
                    or key.startswith(("tts.projector_spk.", "tts.head_code.0."))
                    or key == "tts.model.embed_tokens.weight"
                ):
                    continue
                else:
                    name = key.removeprefix("tts.")
                if name.startswith("projector_semantic."):
                    name = "projector." + name.removeprefix("projector_semantic.")
                elif name.startswith("emb_code.0."):
                    name = "emb_code." + name.removeprefix("emb_code.0.")
                else:
                    pass
                state[name] = checkpoint.get_tensor(key)
            magnitude = checkpoint.get_tensor(
                "tts.head_code.0.parametrizations.weight.original0"
            ).float()
            direction = checkpoint.get_tensor(
                "tts.head_code.0.parametrizations.weight.original1"
            ).float()
            state["head_code.weight"] = (
                magnitude * direction / direction.norm(dim=1, keepdim=True)
            )
        self.load_state_dict(state, strict=True, assign=True)

    def user_audio_prefix(self, aut_tokens: Tensor) -> Tensor:
        projected = self.projector(aut_tokens.to(self.audio_slot))
        if self.spec.normalize_projected_hidden:
            projected = F.normalize(projected, p=2, dim=-1)
        else:
            pass
        return self.audio_slot + projected

    def text_conditions(self, text_ids: list[int]) -> Tensor:
        return self.emb_text(
            torch.tensor(text_ids, device=self.audio_slot.device, dtype=torch.long)
        )

    @torch.inference_mode()
    def generate_unit(
        self, inputs: Tensor, turn: TurnState, *, max_codes: int, greedy: bool = False
    ) -> list[int]:
        """Consume every returned code into KV, excluding audio EOS and the sample beyond the cap."""
        start = turn.position
        end = start + inputs.shape[0]
        spec = self.spec
        if max_codes < 0 or end + max_codes > spec.max_position_embeddings:
            raise ValueError("Talker unit exceeds the position budget")
        elif turn.cache is not None:
            sampled = turn.cache.generate_unit(inputs, start, max_codes=max_codes)
        else:
            sampled: list[int] = []
            embeddings = inputs[None]
            positions = torch.arange(start, end, device=inputs.device)[None]
            for step in range(max_codes + 1):
                output = self.model(
                    inputs_embeds=embeddings,
                    position_ids=positions,
                    past_key_values=turn.past,
                    use_cache=True,
                )
                if step == max_codes:
                    break
                else:
                    logits = (
                        self.head_code(output.last_hidden_state[0, -1]).float()
                        / spec.temperature
                    )
                if step and spec.repetition_penalty != 1.0:
                    recent = torch.tensor(
                        sampled[-spec.repetition_window :], device=inputs.device
                    )
                    frequency = torch.bincount(
                        recent, minlength=spec.num_audio_tokens
                    ).float()
                    penalty = spec.repetition_penalty**frequency
                    logits = torch.where(logits < 0, logits * penalty, logits / penalty)
                else:
                    pass
                code = (
                    logits.argmax().view(1)
                    if greedy
                    else torch.multinomial(logits.softmax(-1), 1)
                )
                token_id = int(code.item())
                if token_id == spec.audio_eos_id:
                    break
                else:
                    sampled.append(token_id)
                    embeddings = self.emb_code(code)[None]
                    positions = torch.tensor([[end + step]], device=inputs.device)
        turn.advance(inputs.shape[0], len(sampled))
        return sampled


@dataclass(kw_only=True)
class TalkerSessionState:
    turn: TurnState | None = None
    cache: StaticTalkerCache | None = None
    pending_tokens: list[int] = field(default_factory=list)
    pending_raw_ids: list[int] = field(default_factory=list)
    pending_since_seconds: float | None = None
    last_spoken_seconds: float | None = None
    user_speech_run_frames: int = 0
    user_spoke_since_last_spoken: bool = False
    in_tool_call: bool = False
    tool_call_ids: list[int] = field(default_factory=list)
    user_audio: Tensor | None = None
    received_samples: int = 0

    def append_pcm(self, samples: Tensor, capacity: int) -> None:
        """Write at most one ring's worth of samples, keeping history on the CPU."""
        if self.user_audio is None:
            self.user_audio = torch.empty(capacity, device="cpu", dtype=torch.float32)
        else:
            pass
        samples = samples[-capacity:]
        start = self.received_samples % capacity
        count = min(capacity - start, len(samples))
        self.user_audio[start : start + count].copy_(samples[:count])
        self.user_audio[: len(samples) - count].copy_(samples[count:])
        self.received_samples += len(samples)

    def recent_audio(self) -> Tensor:
        assert self.user_audio is not None
        if self.received_samples <= len(self.user_audio):
            return self.user_audio[: self.received_samples]
        else:
            start = self.received_samples % len(self.user_audio)
            return torch.cat((self.user_audio[start:], self.user_audio[:start]))

    def consume(self, count: int) -> None:
        self.pending_tokens = self.pending_tokens[count:]
        self.pending_raw_ids = self.pending_raw_ids[count:]
        self.pending_since_seconds = (
            self.last_spoken_seconds if self.pending_tokens else None
        )

    def release_turn(self, pool: BatchedTalkerPool | None) -> None:
        if self.turn is not None and self.turn.slot is not None:
            assert pool is not None
            pool.release_slot(self.turn.slot)
        else:
            pass
        self.turn = None

    def close_turn(self, *, pool: BatchedTalkerPool | None = None) -> None:
        self.release_turn(pool)
        # Only a forced position-limit close can leave a new word buffered for the next turn.
        self.last_spoken_seconds = self.pending_since_seconds
        self.user_speech_run_frames = 0
        self.user_spoke_since_last_spoken = False


class SpeechUnit(TypedDict):
    text: str
    codec_tokens: list[int]
    speech_turn_start: bool
    end_of_turn: bool
    ends_previous_turn: bool
    is_listen: bool
    is_speech_cut: bool
    delegates: list[str]
    talker_conditions: list[int]


def silent_unit() -> SpeechUnit:
    return SpeechUnit(
        text="",
        codec_tokens=[],
        speech_turn_start=False,
        end_of_turn=False,
        ends_previous_turn=False,
        is_listen=True,
        is_speech_cut=False,
        delegates=[],
        talker_conditions=[],
    )


def pcm_payload(chunk: TimedChunk) -> bytes | None:
    if (
        isinstance(chunk.payload, bytes)
        and chunk.format == "pcm16"
        and chunk.modality == "audio"
        and len(chunk.payload) % 2 == 0
    ):
        return chunk.payload
    else:
        return None


def extract_spoken_and_tools(
    token_ids: list[int],
    state: TalkerSessionState,
    special: NexTickTokenIds,
    talker: NexTickTalkerSpec,
    tokenizer: PreTrainedTokenizerBase,
) -> tuple[list[int], list[str]]:
    """Map the first turn only and decode the contents of completed tool spans across decisions."""
    spoken: list[int] = []
    delegates: list[str] = []
    ended = False
    for token_id in token_ids:
        if token_id == special.turn_eos:
            # A tool span after this boundary can still extend into the next decision.
            if not ended:
                spoken.append(talker.turn_eos_id)
                ended = True
            else:
                pass
        elif token_id == special.tool_call_start:
            state.in_tool_call = True
        elif token_id == special.tool_call_end:
            if state.in_tool_call and state.tool_call_ids:
                delegates.append(
                    tokenizer.decode(
                        state.tool_call_ids, clean_up_tokenization_spaces=False
                    )
                )
            else:
                pass
            state.in_tool_call = False
            state.tool_call_ids.clear()
        elif (
            token_id >= talker.shared_text_vocab
            or token_id in (special.chunk_eos, special.pad)
            or token_id in special.window
        ):
            continue
        elif state.in_tool_call:
            state.tool_call_ids.append(token_id)
        elif not ended:
            spoken.append(token_id)
        else:
            pass
    return spoken, delegates


def is_word_boundary(character: str) -> bool:
    return (
        character.isspace()
        or unicodedata.category(character).startswith("P")
        or "\u3400" <= character <= "\u9fff"
        or "\u3040" <= character <= "\u30ff"
        or "\uac00" <= character <= "\ud7af"
        or "\U00020000" <= character <= "\U000323af"
    )


class NexTickTalkerHooks(BatchedSessionHooks):
    """Keep PCM on every append, advancing the Talker only on decisions or stream end."""

    def __init__(
        self,
        decoder: TalkerDecoder,
        bundle: NexTickBundle,
        tokenizer: PreTrainedTokenizerBase,
        *,
        aut_encoder: LazyAuTEncoder | None = None,
        settings: NexTickTalkerSettings | None = None,
        pool: BatchedTalkerPool | None = None,
        static_caches: int = 0,
    ) -> None:
        self.decoder: TalkerDecoder = decoder
        self.bundle: NexTickBundle = bundle
        self.tokenizer: PreTrainedTokenizerBase = tokenizer
        self.settings: NexTickTalkerSettings = settings or NexTickTalkerSettings()
        self.gather_window_ms: float = self.settings.gather_window_ms
        self.pool: BatchedTalkerPool | None = pool
        if pool is not None and static_caches:
            raise ValueError("Choose either pooled or per-session Talker caches")
        else:
            pass
        self.spec: NexTickTalkerSpec = decoder.spec
        mode = self.settings.user_audio_mode or self.spec.user_audio_mode
        if mode == "aut" and aut_encoder is None:
            raise ValueError("aut mode requires a Qwen3-ASR audio encoder")
        else:
            self.aut_encoder: LazyAuTEncoder | None = (
                aut_encoder if mode == "aut" else None
            )
        self.states: dict[SessionIdentity, TalkerSessionState] = {}
        self.free_caches: list[StaticTalkerCache] = [
            StaticTalkerCache(decoder, graph=self.settings.cuda_graph)
            for _ in range(static_caches)
        ]

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        if session_identity in self.states:
            raise ValueError("Talker session is already open")
        else:
            self.states[session_identity] = TalkerSessionState(
                cache=self.free_caches.pop() if self.free_caches else None
            )

    def close(self, session_identity: SessionIdentity) -> None:
        state = self.states.pop(session_identity, None)
        if state is None:
            return
        else:
            state.close_turn(pool=self.pool)
        if state.cache is not None:
            self.free_caches.append(state.cache)
        else:
            pass

    def usage(self, session_identity: SessionIdentity) -> ResourceUsage:
        state = self.states[session_identity]
        return ResourceUsage(
            bytes=state.user_audio.nbytes if state.user_audio is not None else 0,
            kv_tokens=state.turn.position if state.turn else 0,
        )

    def gathers_peers(self, payload: StagePayload, chunk: TimedChunk) -> bool:
        return chunk.eos or (
            isinstance(payload.data, dict)
            and payload.data.get("is_decision") is True
            and bool(payload.data.get("token_ids"))
        )

    def try_fast_append(self, append: SessionAppend) -> StagePayload | None:
        chunk, data = append.chunk, append.payload.data
        pcm = pcm_payload(chunk)
        state = self.states.get(append.context.session_identity)
        if chunk.eos or pcm is None or not isinstance(data, dict) or state is None:
            return None
        elif data.get("is_decision") is not True:
            # Non-decision ticks only observe PCM even while a turn is open.
            if pcm:
                self.observe_pcm(state, pcm)
            else:
                pass
            append.payload.data = silent_unit()
            return append.payload
        elif data.get("token_ids") or state.pending_tokens:
            return None
        elif state.turn is not None:
            end_seconds = data.get(
                "decision_end_seconds", state.last_spoken_seconds or 0.0
            )
            if not isinstance(end_seconds, (float, int)) or not math.isfinite(
                end_seconds
            ):
                return None
            else:
                silent_for = (
                    0.0
                    if state.last_spoken_seconds is None
                    else max(0.0, end_seconds - state.last_spoken_seconds)
                )
            if silent_for + EVENT_ARRIVAL_TOLERANCE >= min(
                self.settings.barge_in_silence_seconds,
                self.settings.turn_silence_timeout_seconds,
            ):
                return None
            else:
                pass
        else:
            pass
        if pcm:
            self.observe_pcm(state, pcm)
        else:
            pass
        append.payload.data = silent_unit()
        return append.payload

    def observe_pcm(self, state: TalkerSessionState, pcm: bytes) -> None:
        """Detect user speech on the CPU even between decisions and without an AuT encoder."""
        samples = torch.from_numpy(
            np.frombuffer(pcm, dtype="<i2").astype(np.float32) / PCM16_SCALE
        )
        rule = self.bundle.speech_onsets
        for is_speech in speech_frame_flags(samples, rule, SAMPLE_RATE):
            state.user_speech_run_frames = (
                state.user_speech_run_frames + 1 if is_speech else 0
            )
            if state.user_speech_run_frames >= rule.speech_frames and (
                state.turn is not None or state.pending_tokens
            ):
                state.user_spoke_since_last_spoken = True
            else:
                pass
        if self.aut_encoder is not None:
            state.append_pcm(samples, self.spec.user_audio_chunks * SAMPLE_RATE)
        else:
            pass

    def flush_count(
        self,
        state: TalkerSessionState,
        previous_count: int,
        end_seconds: float,
        final: bool,
    ) -> int:
        """Choose the complete prefix to speak, preserving any word that just began."""
        pending = state.pending_raw_ids
        count = len(pending)
        if not count:
            return 0
        elif state.turn is None:
            minimum = self.settings.first_unit_min_tokens
            max_wait = self.settings.first_unit_max_wait_seconds
        else:
            minimum = self.settings.unit_min_tokens
            max_wait = self.settings.unit_max_wait_seconds
        assert state.pending_since_seconds is not None
        waited = end_seconds - state.pending_since_seconds
        due = waited + EVENT_ARRIVAL_TOLERANCE >= max_wait
        paused = previous_count == count
        if paused and not (final or due):
            return 0
        else:
            text = self.tokenizer.decode(pending, clean_up_tokenization_spaces=False)
        if final or paused:
            # A pause can release complete words while the next decision completes a split character.
            while count and text.endswith("\ufffd"):
                count -= 1
                text = self.tokenizer.decode(
                    pending[:count], clean_up_tokenization_spaces=False
                )
            return count
        else:
            valid = bool(text) and not text.endswith("\ufffd")
        if valid and (
            minimum == 1
            or (text[-1] in CLAUSE_ENDINGS and (state.turn is None or count >= minimum))
        ):
            return count
        else:
            pass
        # A decision can contain both the end of the pending word and the first token of the next.
        for split in range(max(previous_count, minimum), count):
            incoming = self.tokenizer.decode(
                pending[split:], clean_up_tokenization_spaces=False
            )
            if incoming and is_word_boundary(incoming[0]):
                prefix = self.tokenizer.decode(
                    pending[:split], clean_up_tokenization_spaces=False
                )
                if prefix and not prefix.endswith("\ufffd"):
                    return split
                else:
                    pass
            else:
                pass
        if valid and (due or (count >= minimum and is_word_boundary(text[-1]))):
            return count
        else:
            return 0

    def prepare_unit(
        self,
        state: TalkerSessionState,
        data: Mapping[str, object],
        *,
        eos: bool = False,
        pcm: bytes = b"",
    ) -> SpeechUnit:
        """Update CPU state and return a unit whose conditions, if any, still need decoding."""
        if pcm:
            self.observe_pcm(state, pcm)
        else:
            pass
        result = silent_unit()
        if data.get("is_decision") is not True:
            if not eos:
                return result
            else:
                spoken, delegates = [], []
        else:
            token_ids = data["token_ids"]
            if not isinstance(token_ids, list) or any(
                type(token) is not int or token < 0 for token in token_ids
            ):
                raise ValueError(
                    "NexTick decisions require nonnegative integer token IDs"
                )
            else:
                spoken, delegates = extract_spoken_and_tools(
                    token_ids, state, self.bundle.token_ids, self.spec, self.tokenizer
                )
        result["delegates"] = delegates
        has_turn_eos = bool(spoken and spoken[-1] == self.spec.turn_eos_id)
        if has_turn_eos:
            spoken.pop()
        else:
            pass
        end_seconds = data.get("decision_end_seconds", state.last_spoken_seconds or 0.0)
        if not isinstance(end_seconds, (float, int)) or not math.isfinite(end_seconds):
            raise ValueError("Invalid NexTick decision_end_seconds")
        else:
            previous_count = len(state.pending_tokens)
        final = has_turn_eos or eos
        interrupted = False
        if spoken:
            state.last_spoken_seconds = end_seconds
            state.user_spoke_since_last_spoken = False
            if not previous_count:
                state.pending_since_seconds = end_seconds
            else:
                pass
            # All ordinary text IDs are shared. Only turn EOS requires remapping.
            state.pending_raw_ids.extend(spoken)
            state.pending_tokens.extend(spoken)
        elif not previous_count and state.turn is None:
            return result
        elif not final:
            # Unit deadlines can release words during a pause without restarting the turn clock.
            silent_for = (
                0.0
                if state.last_spoken_seconds is None
                else max(0.0, end_seconds - state.last_spoken_seconds)
            )
            timeout = (
                self.settings.barge_in_silence_seconds
                if state.user_spoke_since_last_spoken
                else self.settings.turn_silence_timeout_seconds
            )
            final = silent_for + EVENT_ARRIVAL_TOLERANCE >= timeout
            interrupted = final and state.user_spoke_since_last_spoken
        else:
            pass
        count = (
            0
            if interrupted
            else self.flush_count(state, previous_count, end_seconds, final)
        )
        if not count and not final:
            return result
        elif count:
            result["text"] = self.tokenizer.decode(
                state.pending_raw_ids[:count], clean_up_tokenization_spaces=False
            )
            result["talker_conditions"] = state.pending_tokens[:count]
        else:
            pass
        state.consume(len(state.pending_tokens) if final else count)
        if has_turn_eos and (count or state.turn is not None):
            result["talker_conditions"].append(self.spec.turn_eos_id)
        else:
            pass
        if result["talker_conditions"]:
            result["end_of_turn"] = final
        elif final:
            if state.turn is not None:
                result.update(end_of_turn=True, is_speech_cut=interrupted or eos)
            else:
                pass
            state.close_turn(pool=self.pool)
        else:
            pass
        return result

    def position_limit(self, turn: TurnState) -> int:
        if turn.slot is None:
            return self.spec.max_position_embeddings
        else:
            assert self.pool is not None
            return self.pool.length

    def unit_inputs(
        self, state: TalkerSessionState, result: SpeechUnit, tokens: Tensor
    ) -> tuple[TurnState, Tensor, int]:
        """Open a turn only when text is ready and reserve space for its last returned code."""
        pool = self.pool
        turn = state.turn
        if turn is not None and turn.position + len(tokens) + 1 >= self.position_limit(
            turn
        ):
            # Roll over the decoder without clearing the current decision's silence clock.
            state.release_turn(pool)
            result["ends_previous_turn"] = True
            turn = None
        else:
            pass
        result["speech_turn_start"] = turn is None
        if turn is None:
            if self.aut_encoder is not None and state.received_samples:
                prefix = self.decoder.user_audio_prefix(
                    self.aut_encoder.encode_pcm(state.recent_audio())
                )
                tokens = torch.cat((prefix, tokens))
            else:
                pass
            turn = TurnState(cache=state.cache)
            if pool is not None and len(tokens) + 1 < pool.length:
                turn.slot = pool.acquire_slot()
            else:
                pass
            state.turn = turn
        else:
            pass
        inputs = torch.cat((tokens, self.decoder.audio_bos[None]))
        cap = (
            self.spec.max_codes_final_unit
            if result["end_of_turn"]
            else self.spec.max_codes_per_unit
        )
        available = self.position_limit(turn) - turn.position - len(inputs)
        if available < 1:
            raise ValueError("Talker has no remaining positions for this unit")
        elif available <= cap:
            logger.warning(
                f"Closing Talker turn at the position limit with up to {available} codes"
            )
            cap = available
            result["end_of_turn"] = True
        else:
            pass
        return turn, inputs, cap

    @torch.inference_mode()
    def synthesize_batch(
        self, pending: list[tuple[TalkerSessionState, SpeechUnit]]
    ) -> None:
        """Run one embedding lookup and one pooled decode for all ready sessions."""
        decoder = self.decoder
        pool = self.pool
        conditions = [result["talker_conditions"] for _, result in pending]
        text = decoder.text_conditions([token for ids in conditions for token in ids])
        embeddings = text.split([len(ids) for ids in conditions])
        requests: list[BatchedUnitRequest] = []
        pooled: list[tuple[TurnState, SpeechUnit]] = []
        try:
            for (state, result), tokens in zip(pending, embeddings, strict=True):
                turn, inputs, cap = self.unit_inputs(state, result, tokens)
                if turn.slot is not None:
                    requests.append(
                        BatchedUnitRequest(turn.slot, inputs, turn.position, cap)
                    )
                    pooled.append((turn, result))
                else:
                    # An overflow turn keeps its dynamic cache until it ends, even if a slot frees up.
                    result["codec_tokens"] = decoder.generate_unit(
                        inputs,
                        turn,
                        max_codes=cap,
                        greedy=pool is not None and pool.greedy,
                    )
            if requests:
                assert pool is not None
                outputs = pool.generate_batch(requests)
                for (turn, result), request, codes in zip(
                    pooled, requests, outputs, strict=True
                ):
                    turn.advance(len(request.inputs), len(codes))
                    result["codec_tokens"] = codes
            else:
                pass
        except Exception:
            # A partial prefill cannot be resumed, including for offline callers without a scheduler.
            for state, _ in pending:
                state.close_turn(pool=pool)
            raise
        for state, result in pending:
            result["is_listen"] = False
            if result["end_of_turn"]:
                state.close_turn(pool=pool)
            else:
                pass

    def unit(
        self,
        state: TalkerSessionState,
        data: Mapping[str, object],
        *,
        eos: bool = False,
        pcm: bytes = b"",
    ) -> SpeechUnit:
        """Process one standalone append with the same state transitions as the scheduler."""
        result = self.prepare_unit(state, data, eos=eos, pcm=pcm)
        if result["talker_conditions"]:
            self.synthesize_batch([(state, result)])
        else:
            pass
        return result

    def append_batch(self, appends: list[SessionAppend]) -> list[StagePayload]:
        pending: list[tuple[TalkerSessionState, SpeechUnit]] = []
        for append in appends:
            chunk = append.chunk
            pcm = pcm_payload(chunk)
            if pcm is None:
                raise ValueError("NexTick Talker requires mono PCM16 audio")
            elif not isinstance(append.payload.data, dict):
                raise ValueError("Missing NexTick decision record")
            else:
                state = self.states[append.context.session_identity]
                result = self.prepare_unit(
                    state, append.payload.data, eos=chunk.eos, pcm=pcm
                )
                append.payload.data = result
                if result["talker_conditions"]:
                    pending.append((state, result))
                else:
                    pass
        if pending:
            self.synthesize_batch(pending)
        else:
            pass
        return [append.payload for append in appends]

    def warm_up_serving_thread(self) -> None:
        if self.pool is not None:
            self.pool.warm_up()
        else:
            pass
        for cache in self.free_caches:
            cache.warm_up()
        if self.aut_encoder is not None:
            self.aut_encoder.warm_up()
        else:
            pass
        turn = TurnState(cache=self.free_caches[0] if self.free_caches else None)
        self.decoder.generate_unit(self.decoder.audio_bos[None], turn, max_codes=1)


def create_talker_scheduler(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: Literal["float32", "float16", "bfloat16"] = DEFAULT_TALKER_SETTINGS.dtype,
    max_open_sessions: int = DEFAULT_MAX_SESSIONS,
    cuda_graph: bool = DEFAULT_TALKER_SETTINGS.cuda_graph,
    user_audio_mode: Literal["aut", "none", "off"] | None = None,
    gather_window_ms: float = DEFAULT_TALKER_SETTINGS.gather_window_ms,
    max_active_turns: int | None = DEFAULT_TALKER_SETTINGS.max_active_turns,
    max_turn_positions: int = DEFAULT_TALKER_SETTINGS.max_turn_positions,
    aut_path: str | None = None,
    first_unit_min_tokens: int = DEFAULT_TALKER_SETTINGS.first_unit_min_tokens,
    first_unit_max_wait_seconds: float = DEFAULT_TALKER_SETTINGS.first_unit_max_wait_seconds,
    unit_min_tokens: int = DEFAULT_TALKER_SETTINGS.unit_min_tokens,
    unit_max_wait_seconds: float = DEFAULT_TALKER_SETTINGS.unit_max_wait_seconds,
    turn_silence_timeout_seconds: float = DEFAULT_TALKER_SETTINGS.turn_silence_timeout_seconds,
    barge_in_silence_seconds: float = DEFAULT_TALKER_SETTINGS.barge_in_silence_seconds,
) -> SessionScheduler:
    directory = Path(model_path)
    bundle = NexTickBundle.load(directory)
    spec = NexTickTalkerSpec.load(directory)
    settings = NexTickTalkerSettings(
        user_audio_mode=user_audio_mode or spec.user_audio_mode,
        aut_path=aut_path or spec.aut_path,
        cuda_graph=cuda_graph,
        gather_window_ms=gather_window_ms,
        max_active_turns=max_active_turns,
        max_turn_positions=max_turn_positions,
        dtype=dtype,
        first_unit_min_tokens=first_unit_min_tokens,
        first_unit_max_wait_seconds=first_unit_max_wait_seconds,
        unit_min_tokens=unit_min_tokens,
        unit_max_wait_seconds=unit_max_wait_seconds,
        turn_silence_timeout_seconds=turn_silence_timeout_seconds,
        barge_in_silence_seconds=barge_in_silence_seconds,
    )
    concrete = resolve_concrete_device(device, gpu_id)
    model_dtype = getattr(torch, settings.dtype)
    if settings.user_audio_mode == "aut":
        if not settings.aut_path:
            raise ValueError(
                "Set talker.aut_path to a Qwen3-ASR directory or use user_audio_mode=none"
            )
        else:
            encoder = LazyAuTEncoder(
                directory / settings.aut_path,
                device=concrete,
                dtype=model_dtype,
                user_audio_chunks=spec.user_audio_chunks,
                condition_dim=spec.condition_dim,
            )
    else:
        encoder = None
    decoder = TalkerDecoder(spec, directory / spec.weights, concrete, model_dtype)
    pool = BatchedTalkerPool(
        decoder,
        max_slots=settings.max_active_turns or min(max_open_sessions, 48),
        max_positions=settings.max_turn_positions,
        graph=settings.cuda_graph,
    )
    hooks = NexTickTalkerHooks(
        decoder,
        bundle,
        AutoTokenizer.from_pretrained(bundle.llm_dir, local_files_only=True),
        aut_encoder=encoder,
        settings=settings,
        pool=pool,
    )
    return SessionScheduler(
        hooks, max_open_sessions=max_open_sessions, batch_sessions=True
    )
