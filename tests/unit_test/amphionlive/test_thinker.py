# SPDX-License-Identifier: Apache-2.0
"""Unit and GPU parity tests for AmphionLive Stage 1 fusion and Thinker."""

from __future__ import annotations

import os
import queue
import statistics
import threading
from array import array
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, create_autospec

import pytest
import torch
from pydantic import ValidationError
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
from sglang.srt.managers.io_struct import SessionParams, TokenizedGenerateReqInput
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool, MHATokenToKVPool
from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    ForwardMode,
    PPProxyTensors,
)
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
)
from sglang.srt.models.qwen3 import Qwen3ForCausalLM as SGLangQwen3ForCausalLM
from sglang.srt.models.qwen3_5_text import Qwen3_5ForCausalLM as SGLangQwen35ForCausalLM
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.srt.session.session_controller import Session
from transformers import AutoTokenizer, Qwen3ForCausalLM
from transformers.cache_utils import Cache
from transformers.models.qwen3_5 import Qwen3_5ForCausalLM

from sglang_omni.admission import ContextExhaustedError
from sglang_omni.models.amphionlive.config import (
    AmphionLiveContextWindowConfig,
    Variants,
)
from sglang_omni.models.amphionlive.fusion import (
    CONTROL_SLOTS,
    YIELD_CONTROL_SLOT,
    AudioProjector,
    DuplexHeads,
    UserChannelFusion,
)
from sglang_omni.models.amphionlive.spec import (
    AMPHIONLIVE_INSERT_FORMAT,
    AmphionLiveSpec,
    DecodePresetSpec,
    FrontendContract,
    ModelArchitectureType,
    SessionMode,
    SessionPromptLayout,
    ToolSchemaSpec,
    YieldAudioSpec,
    YieldReadoutMode,
)
from sglang_omni.models.amphionlive.thinker import (
    DEFAULT_CONTEXT_LENGTH,
    DUPLEX_HEAD_WEIGHT_PREFIXES,
    IDLE_PAUSE_QUIET_FRAMES,
    MAX_TOOL_TOKENS,
    MAX_VAD_HISTORY_BLOCKS,
    TALKER_SPEAKING_CONTROL_FORMAT,
    TALKER_SPEAKING_CONTROL_TYPE,
    ActiveReplyState,
    AmphionLiveQwen3ForCausalLM,
    AmphionLiveQwen35ForCausalLM,
    AmphionLiveSessionState,
    AmphionLiveThinkerAdapter,
    AmphionLiveThinkerEngineBuilder,
    AmphionLiveThinkerRunner,
    AmphionLiveUnitRequestData,
    build_hybrid_decode_cuda_graph_bs,
    build_prefill_token_buckets,
    check_context_window_kv_cache,
    checked_tool_call,
    create_thinker_scheduler,
    is_duplex_head_weight_name,
    materialize_prefill_fusion_batch,
    max_burst_tokens,
    parse_tool_call,
    slice_fusion_suffix,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import (
    SESSION_METADATA_KEY,
    SessionIdentity,
    SessionOperation,
    TimedChunk,
)
from sglang_omni.scheduling.generation_batch_policy import (
    build_generation_batch_overrides,
)
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.ar_session import (
    ARSessionBridge,
    BridgeSession,
    SessionUnit,
)
from sglang_omni.scheduling.sglang_backend.history_cut import attention_kv_cache
from sglang_omni.scheduling.types import (
    ModelRunnerOutput,
    RequestOutput,
    SchedulerOutput,
    SchedulerRequest,
)
from tests.unit_test.fixtures.accelerator import require_cuda
from tests.unit_test.fixtures.amphionlive_tokenizer import (
    FakeTokenEncoding,
    MinimalChatTokenizer,
)
from tests.unit_test.fixtures.ar_session import ar_session_scheduler

WINDOW_OFF = AmphionLiveContextWindowConfig(sliding_window_mode="off")
ROPE_THETA = 1_000_000.0


class WordChatTokenizer(MinimalChatTokenizer):
    """One token per whitespace word, so window tests size prompts and inserts in words."""

    def __call__(
        self, text: str, *, add_special_tokens: bool = False
    ) -> FakeTokenEncoding:
        if add_special_tokens:
            raise ValueError("WordChatTokenizer expects add_special_tokens=False")
        else:
            pass
        token_ids = [
            self.token_to_id.get(word, 20 + sum(ord(ch) for ch in word) % 50)
            for word in text.split()
        ]
        return FakeTokenEncoding(input_ids=token_ids or [20])


class MinimalBackboneDouble:
    """Minimal embedding provider for CPU adapter unit tests."""

    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        self.embeddings: torch.nn.Embedding = torch.nn.Embedding(
            vocab_size, hidden_size
        )

    def get_input_embeddings(self) -> torch.nn.Embedding:
        return self.embeddings


def make_test_spec(*, hidden_size: int = 32, encoder_dim: int = 16) -> AmphionLiveSpec:
    return AmphionLiveSpec(
        model_dir=Path("."),
        model_type="qwen3",
        hidden_size=hidden_size,
        vocab_size=128,
        pad_token_id=0,
        im_start_token_id=10,
        im_end_token_id=11,
        tool_open_token_id=12,
        tool_close_token_id=13,
        speech_delay_frames=1,
        user_frame_lag=1,
        encoder_dim=encoder_dim,
        fusion_dim=16,
        fusion_window_frames=7,
        open_user_norm=False,
        yield_audio=YieldAudioSpec(
            audio_dim=encoder_dim,
            dim=16,
            window_frames=9,
            num_layers=2,
            num_heads=4,
            ffn_mult=2,
            null_hidden=True,
            banded=True,
        ),
        fused_call_after_reply=True,
        header_frames=0,
        decode_preset=DecodePresetSpec(
            yield_readout="null",
            yield_threshold=0.03,
            yield_window=3,
            min_user_speech_frames=3,
            yield_speech_grace_frames=3,
            start_pad_bias=-1.5,
            bias_window_start_frames=10,
            bias_window_end_frames=38,
        ),
    )


def make_test_layout(tokenizer: MinimalChatTokenizer) -> SessionPromptLayout:
    contract = FrontendContract(
        protocol="duplex_v5_1",
        system_prompt="You are a voice agent.",
        qa_system_prompt="You are a helpful voice assistant.",
        tool_schemas=(
            ToolSchemaSpec(
                name="delegate",
                description="Delegate task",
                parameters={"type": "object", "properties": {}, "required": []},
            ),
        ),
        sha256="0" * 64,
        qa_sha256="0" * 64,
    )
    return SessionPromptLayout(tokenizer, contract)


@pytest.mark.parametrize("open_user_norm", [False, True])
def test_audio_projector_and_user_channel_fusion_incremental_matches_full(
    open_user_norm: bool,
) -> None:
    """Step-by-step causal fusion with history must equal full-sequence forward."""
    torch.manual_seed(7)
    projector = AudioProjector(input_dim=16, hidden_size=32).eval()
    fusion = UserChannelFusion(
        hidden_size=32,
        dim=16,
        window_frames=7,
        num_layers=2,
        num_heads=4,
        ffn_mult=2,
        open_user_norm=open_user_norm,
    ).eval()
    with torch.no_grad():
        fusion.residual_scale.fill_(0.25)
        fusion.open_user_scale.fill_(0.15)
        if open_user_norm:
            fusion.text_rms.fill_(0.8)
        else:
            pass

        encoder_frames = torch.randn(2, 12, 16)
        user_embeds = projector(encoder_frames)
        text_embeds = torch.randn(2, 12, 32)
        is_closed = torch.tensor(
            [
                [
                    True,
                    True,
                    False,
                    False,
                    False,
                    True,
                    True,
                    False,
                    True,
                    False,
                    True,
                    True,
                ],
                [
                    True,
                    False,
                    False,
                    True,
                    True,
                    True,
                    False,
                    False,
                    False,
                    True,
                    True,
                    False,
                ],
            ]
        )
        fused_full, projected_full = fusion(text_embeds, user_embeds, is_closed)

        history: torch.Tensor | None = None
        incremental_outputs: list[torch.Tensor] = []
        keep_len = fusion.window_frames - 1
        for frame_index in range(12):
            fused_step, projected_step = fusion(
                text_embeds[:, frame_index : frame_index + 1],
                user_embeds[:, frame_index : frame_index + 1],
                is_closed[:, frame_index : frame_index + 1],
                history=history,
            )
            incremental_outputs.append(fused_step)
            if history is None:
                history = projected_step[:, -keep_len:]
            else:
                history = torch.cat([history, projected_step], dim=1)[:, -keep_len:]
        fused_incremental = torch.cat(incremental_outputs, dim=1)

    assert projected_full.shape == (2, 12, 16)
    assert torch.allclose(fused_full, fused_incremental, atol=1e-5, rtol=1e-5)


def test_causal_audio_yield_head_incremental_and_state_aware_readout() -> None:
    """Yield head incremental history matches full forward and respects h_t vs h_null readout."""
    torch.manual_seed(11)
    spec = make_test_spec(hidden_size=32, encoder_dim=16)
    heads = DuplexHeads(
        hidden_size=spec.hidden_size,
        encoder_dim=spec.encoder_dim,
        fusion_dim=spec.fusion_dim,
        fusion_window_frames=spec.fusion_window_frames,
        open_user_norm=spec.open_user_norm,
        yield_audio=spec.yield_audio,
    ).eval()
    assert heads.audio_yield_head is not None
    with torch.no_grad():
        heads.audio_yield_head.readout[-1].weight.uniform_(-0.2, 0.2)
        heads.audio_yield_head.readout[-1].bias.fill_(0.05)
        assert heads.audio_yield_head.null_hidden is not None
        heads.audio_yield_head.null_hidden.uniform_(-0.5, 0.5)

        hidden_states = torch.randn(1, 10, 32)
        encoder_frames = torch.randn(1, 10, 16)
        is_text = torch.tensor(
            [[False, False, True, True, True, False, True, False, True, False]]
        )

        null_hidden_states = torch.where(
            is_text.unsqueeze(-1), heads.audio_yield_head.null_hidden, hidden_states
        )
        real_residuals, full_history = heads.audio_yield_head(
            hidden_states, encoder_frames
        )
        null_residuals, _ = heads.audio_yield_head(null_hidden_states, encoder_frames)
        real_logits = (
            heads.control_head(hidden_states)[..., YIELD_CONTROL_SLOT] + real_residuals
        )
        null_logits = (
            heads.control_head(null_hidden_states)[..., YIELD_CONTROL_SLOT]
            + null_residuals
        )
        histories: list[torch.Tensor | None] = [None, None, None]
        for frame_index in range(10):
            result = heads.readout_yield_logits_batched(
                hidden_states[:, frame_index].expand(3, -1),
                encoder_frames[:, frame_index].expand(3, -1),
                audio_histories=histories,
                text_frames=is_text[:, frame_index].expand(3).tolist(),
                readouts=["real", "null", "either"],
                null_logit_penalties=[0.0, 0.0, 0.5],
            )
            histories = result.audio_histories
            expected_real = real_logits[0, frame_index]
            expected_null = null_logits[0, frame_index]
            expected = torch.stack(
                [
                    expected_real,
                    expected_null,
                    torch.maximum(expected_real, expected_null - 0.5),
                ]
            )
            torch.testing.assert_close(
                result.selected_logits, expected, atol=1e-5, rtol=1e-5
            )

    assert heads.control_embedding.weight.shape == (CONTROL_SLOTS, 32)
    for history in histories:
        assert history is not None
        torch.testing.assert_close(history, full_history)


@pytest.mark.parametrize(
    ("raw_text", "expected_name", "expected_args", "delegate_mode"),
    [
        (
            "<tool_call><function=delegate><parameter=task>check logs</parameter></function></tool_call>",
            "delegate",
            {"task": "check logs"},
            "steer",
        ),
        (
            "<tool_call><function=set_volume><parameter=level>50</parameter><parameter=mute>false</parameter></function></tool_call>",
            "set_volume",
            {"level": "50", "mute": "false"},
            "steer",
        ),
    ],
)
def test_checked_tool_call_parsing_accepts_valid_envelopes(
    raw_text: str,
    expected_name: str,
    expected_args: dict[str, str],
    delegate_mode: str,
) -> None:
    """Valid XML tool_call envelopes parse name, arguments, and delegate_mode."""
    parsed = checked_tool_call(raw_text, delegate_mode=delegate_mode)
    assert parsed.name == expected_name
    assert parsed.arguments == expected_args
    assert parsed.text == raw_text
    if expected_name == "delegate":
        assert parsed.delegate_mode == delegate_mode
    else:
        assert parsed.delegate_mode is None
    loose_name, loose_args = parse_tool_call(raw_text)
    assert loose_name == expected_name
    assert loose_args == expected_args


@pytest.mark.parametrize(
    "malformed_text",
    [
        "<tool_call><function=delegate></function>",
        "<tool_call>garbage</tool_call>",
        "<tool_call><function=bad name></function></tool_call>",
        "<tool_call><function=f><parameter=a>1</parameter><parameter=a>2</parameter></function></tool_call>",
        "<tool_call><function=f>trailing<parameter=a>1</parameter></function></tool_call>",
    ],
)
def test_checked_tool_call_rejects_malformed_envelopes(malformed_text: str) -> None:
    """Malformed, incomplete, or duplicate-parameter tool calls must raise ValueError."""
    with pytest.raises(ValueError):
        checked_tool_call(malformed_text)


def test_session_state_yield_window_speech_gate_bias_window_and_barge_replay() -> None:
    """Verify windowed yield accumulation, speech grace gating, bias_window, and replay collection."""
    preset = DecodePresetSpec(
        yield_readout="null",
        yield_threshold=0.05,
        yield_window=3,
        min_user_speech_frames=3,
        yield_speech_grace_frames=2,
        start_pad_bias=-1.5,
        bias_window_start_frames=2,
        bias_window_end_frames=5,
    )
    state = AmphionLiveSessionState(
        mode="qa",
        decode_preset=preset,
        system_ids=[1, 2],
        prev_token_id=0,
    )
    # Bias window opens 2..5 frames after the user stops speaking and closes on mark_answered.
    state.block_listening = [True, True, False, False, False, False, False, False]
    state.block_talking_over = [False, False, False, True, True, True, False, False]
    assert not state.is_bias_open(1, user_frame_lag=1)
    assert not state.is_bias_open(2, user_frame_lag=1)
    assert not state.is_bias_open(3, user_frame_lag=1)
    assert state.is_bias_open(4, user_frame_lag=1)
    assert state.is_bias_open(7, user_frame_lag=1)
    assert not state.is_bias_open(8, user_frame_lag=1)
    state.mark_answered()
    assert not state.is_bias_open(4, user_frame_lag=1)

    # Windowed yield holds when user speech < min_user_speech_frames and fires once confirmed.
    state.active_reply = ActiveReplyState(reply_id=1, start_frame=2)
    state.frame_index = 4
    fires_held, score_held = state.advance_yield_decision(
        0.06, speaking=True, consumed=False, user_run=1
    )
    assert not fires_held
    assert score_held == pytest.approx(0.06)
    assert state.yield_pending
    assert state.yields_held == 1

    state.frame_index = 5
    fires_confirmed, _ = state.advance_yield_decision(
        0.01, speaking=True, consumed=False, user_run=3
    )
    assert fires_confirmed
    assert not state.yield_pending

    # Replay barge-in collects only open-slot user embeddings from speech onset.
    for frame_idx in range(2, 7):
        state.recent_users.append(
            (frame_idx, torch.full((1, 1, 8), float(frame_idx)), frame_idx == 2)
        )
    replayed = state.collect_barge_frames(6, user_frame_lag=1, reply=state.active_reply)
    assert replayed is not None
    assert len(replayed) == 3
    assert [int(tensor[0, 0, 0].item()) for tensor in replayed] == [4, 5, 6]


def make_session_adapter(
    model_type: ModelArchitectureType = "qwen3",
) -> AmphionLiveThinkerAdapter:
    spec = replace(make_test_spec(), model_type=model_type)
    tokenizer = MinimalChatTokenizer()
    return AmphionLiveThinkerAdapter(
        Mock(),
        Mock(),
        spec=spec,
        layout=make_test_layout(tokenizer),
        tokenizer=tokenizer,
        context_length=1024,
        default_idle_pause=True,
        context_window=WINDOW_OFF,
        rotary_embedding=None,
    )


@pytest.mark.parametrize("model_type", ["qwen3", "qwen3_5_text"])
@pytest.mark.parametrize("system_ids", [[], [-1], [127, 128]])
def test_open_rejects_invalid_system_prefix(
    model_type: ModelArchitectureType, system_ids: list[int]
) -> None:
    adapter = make_session_adapter(model_type)
    identity = SessionIdentity("invalid-prefix")
    with pytest.raises(ValueError, match="system_ids"):
        adapter.open(identity, OmniRequest(None, params={"system_ids": system_ids}))
    assert identity not in adapter.states


def test_route_paused_frame_and_end_active_reply_without_generation() -> None:
    """Bypassed frames must advance VAD history and close the active reply on EOS."""
    adapter = make_session_adapter()
    identity = SessionIdentity("bypass")
    adapter.open(identity, OmniRequest(None, params={"system_ids": [0, 127]}))
    state = adapter.states[identity]
    state.quiet_frames_since_reply = IDLE_PAUSE_QUIET_FRAMES
    scheduler = object.__new__(OmniScheduler)
    scheduler.outbox = queue.Queue()
    bridge = ARSessionBridge(scheduler, adapter)
    scheduler.session_bridge = bridge
    bridge.sessions[identity.id] = BridgeSession(session_identity=identity)

    def route(chunk: TimedChunk, encoder_frame: torch.Tensor | None) -> StagePayload:
        operation = SessionOperation("append", identity, ("thinker",), chunk)
        request = OmniRequest(
            None, metadata={SESSION_METADATA_KEY: operation.to_dict()}
        )
        payload = StagePayload(
            str(chunk.seq), request, {"encoder_frame": encoder_frame, "eos": chunk.eos}
        )
        assert not scheduler.route_session_input(payload)
        assert bridge.sessions[identity.id].unit is None
        return scheduler.outbox.get_nowait().data

    frame = route(
        TimedChunk("audio", 0, 80, 0, b"pcm"), torch.zeros(adapter.spec.encoder_dim)
    )
    assert frame.data["frame_index"] == 0
    assert frame.data["reply_finished"] is False
    assert state.frame_index == 1
    assert (state.block_listening, state.block_talking_over) == ([False], [False])

    state.active_reply = ActiveReplyState(reply_id=7, start_frame=1, token_ids=[23])
    eos = route(TimedChunk("audio", 80, 0, 1, b"", eos=True), None)
    assert eos.data["eos"] and eos.data["reply_finished"]
    assert eos.data["reply_id"] == 7
    assert eos.data["reply_text"] == "t23"
    assert eos.data["reply_done_reason"] == "session_end"
    assert state.active_reply is None


def test_context_refusal_preserves_pending_frame_inputs() -> None:
    adapter = make_session_adapter()
    identity = SessionIdentity("context-limit")
    adapter.open(identity, OmniRequest(None, params={"system_ids": [1]}))
    state = adapter.states[identity]
    state.position_count = adapter.context_length
    replay = [torch.zeros(1, 2, adapter.spec.hidden_size)]
    state.pending_replay_users = replay
    state.pending_barge_frames = replay
    state.pending_inserts.append([23, 24])
    state.prev_token_id = adapter.spec.im_start_token_id
    payload = StagePayload(
        "frame",
        OmniRequest(None),
        {"encoder_frame": torch.zeros(adapter.spec.encoder_dim)},
    )
    with pytest.raises(ValueError, match="context limit"):
        adapter.build(identity, TimedChunk("audio", 0, 80, 0, b"pcm"), payload)
    assert state.pending_replay_users is replay and state.pending_barge_frames is replay
    assert state.pending_inserts == [[23, 24]]
    assert not state.block_listening and not state.block_talking_over
    assert not state.is_open


def test_adapter_placeholder_avoids_bos_and_slices_fusion_suffix() -> None:
    """Adapter avoids BOS stripping on Qwen3, queues inserts, and aligns fusion history."""
    spec = make_test_spec(hidden_size=32, encoder_dim=16)
    tokenizer = MinimalChatTokenizer(bos_token_id=0)
    layout = make_test_layout(tokenizer)
    model = MinimalBackboneDouble(vocab_size=128, hidden_size=32)
    heads = DuplexHeads(
        hidden_size=spec.hidden_size,
        encoder_dim=spec.encoder_dim,
        fusion_dim=spec.fusion_dim,
        fusion_window_frames=spec.fusion_window_frames,
        open_user_norm=spec.open_user_norm,
        yield_audio=spec.yield_audio,
    ).eval()
    adapter = AmphionLiveThinkerAdapter(
        model,
        heads,
        spec=spec,
        layout=layout,
        tokenizer=tokenizer,
        context_length=1024,
        default_idle_pause=False,
        context_window=WINDOW_OFF,
        rotary_embedding=None,
    )
    assert adapter.placeholder_token_id != tokenizer.bos_token_id

    sid = SessionIdentity("cpu-adapter-test")
    adapter.open(sid, OmniRequest(inputs=None, params={"mode": "qa"}))
    empty_chunk = TimedChunk("audio", 0.0, 0.0, 0, b"", format="pcm16")
    with pytest.raises(ValueError, match="must be a mapping"):
        adapter.prepare_unit(
            sid, empty_chunk, StagePayload("invalid", OmniRequest(None), [])
        )
    with pytest.raises(ValueError, match="missing 'encoder_frame'"):
        adapter.prepare_unit(
            sid, empty_chunk, StagePayload("missing", OmniRequest(None), {})
        )
    empty_payload = StagePayload("empty", OmniRequest(None), {"encoder_frame": None})
    assert adapter.prepare_unit(sid, empty_chunk, empty_payload).bypass_generation

    insert_chunk = TimedChunk(
        "text",
        0.0,
        0.0,
        0,
        {"role": "user", "text": "hello"},
        format=AMPHIONLIVE_INSERT_FORMAT,
        eos=False,
    )
    insert_payload = StagePayload(
        "ins-0",
        OmniRequest(inputs=None),
        {
            "encoder_frame": None,
            "insert": {"role": "user", "text": "hello"},
            "frame_index": 0,
            "eos": False,
            "micro_timings": {},
        },
    )
    prep = adapter.prepare_unit(sid, insert_chunk, insert_payload)
    assert prep.bypass_generation
    done_insert = adapter.complete_without_generation(sid, insert_chunk, insert_payload)
    assert isinstance(done_insert.data, dict)
    assert done_insert.data["reply_started"] is False

    frame_chunk = TimedChunk("audio", 0.0, 80.0, 1, b"", format="pcm16", eos=False)
    frame_payload = StagePayload(
        "f-0",
        OmniRequest(inputs=None),
        {
            "encoder_frame": torch.zeros(16),
            "block_rms": 0.001,
            "is_listening_speech": False,
            "is_talking_over_speech": False,
            "frame_index": 0,
            "insert": None,
            "eos": False,
            "micro_timings": {"mel_ms": 0.5},
        },
    )
    listening, talking_over = adapter.extract_vad_flags(
        adapter.states[sid],
        {"is_listening_speech": True, "is_talking_over_speech": False},
    )
    assert listening and not talking_over
    assert adapter.states[sid].pending_inserts == [
        layout.message_token_ids("user", "hello")
    ]
    assert not adapter.prepare_unit(sid, frame_chunk, frame_payload).bypass_generation
    unit_req = adapter.build(sid, frame_chunk, frame_payload)
    materialize_prefill_fusion_batch(
        [unit_req],
        embed_layer=model.get_input_embeddings(),
        heads=heads,
        pad_token_id=spec.pad_token_id,
        fusion_history_len=adapter.fusion_history_len,
    )
    state = adapter.states[sid]
    assert (state.block_listening, state.block_talking_over) == ([False], [False])
    eos_chunk = TimedChunk("audio", 80.0, 0.0, 2, b"", format="pcm16", eos=True)
    eos_payload = StagePayload(
        "eos", OmniRequest(None), {"encoder_frame": None, "eos": True}
    )
    assert adapter.prepare_unit(sid, eos_chunk, eos_payload).bypass_generation
    completed_eos = adapter.complete_without_generation(sid, eos_chunk, eos_payload)
    assert isinstance(completed_eos.data, dict)
    assert completed_eos.data["eos"] is True
    suffix = slice_fusion_suffix(
        state, cached_positions=0, uncached_positions=state.position_count
    )
    assert sum(int(block.shape[0]) for block in suffix) == state.position_count
    assert unit_req.input_ids is not None
    assert unit_req.input_ids.numel() == state.position_count
    assert int(unit_req.input_ids[0].item()) != tokenizer.bos_token_id


def test_duplex_head_weight_filter_skips_all_duplex_head_prefixes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-shard checkpoints with duplex_heads.safetensors must filter head keys before backbone load."""
    for prefix in DUPLEX_HEAD_WEIGHT_PREFIXES:
        assert is_duplex_head_weight_name(f"{prefix}weight")
    assert is_duplex_head_weight_name("fusion.up_proj.weight")
    assert not is_duplex_head_weight_name("model.embed_tokens.weight")
    assert not is_duplex_head_weight_name(
        "model.language_model.layers.0.mlp.up_proj.weight"
    )

    sample_weights = [
        ("fusion.up_proj.weight", torch.zeros(4, 4)),
        ("audio_proj.fc1.weight", torch.zeros(4, 4)),
        ("audio_yield_head.readout.0.weight", torch.zeros(4)),
        ("control_embedding.weight", torch.zeros(5, 4)),
        ("control_head.weight", torch.zeros(5, 4)),
        ("model.embed_tokens.weight", torch.zeros(8, 4)),
        ("model.language_model.norm.weight", torch.zeros(4)),
    ]

    embedding_layer = torch.nn.Embedding(8, 4)
    seen_qwen3: list[str] = []

    def capture_qwen3(
        model_instance: SGLangQwen3ForCausalLM,
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> None:
        assert isinstance(model_instance, AmphionLiveQwen3ForCausalLM)
        for name, _ in weights:
            seen_qwen3.append(name)

    monkeypatch.setattr(SGLangQwen3ForCausalLM, "load_weights", capture_qwen3)
    qwen3_shell = AmphionLiveQwen3ForCausalLM.__new__(AmphionLiveQwen3ForCausalLM)
    torch.nn.Module.__init__(qwen3_shell)
    qwen3_shell.decode_embeds_buffer = None
    monkeypatch.setattr(qwen3_shell, "get_input_embeddings", lambda: embedding_layer)
    qwen3_shell.load_weights(sample_weights)
    assert seen_qwen3 == [
        "model.embed_tokens.weight",
        "model.language_model.norm.weight",
    ]

    seen_qwen35: list[str] = []

    def capture_qwen35(
        model_instance: SGLangQwen35ForCausalLM,
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> set[str]:
        assert isinstance(model_instance, AmphionLiveQwen35ForCausalLM)
        for name, _ in weights:
            seen_qwen35.append(name)
        return set(seen_qwen35)

    monkeypatch.setattr(SGLangQwen35ForCausalLM, "load_weights", capture_qwen35)
    qwen35_shell = AmphionLiveQwen35ForCausalLM.__new__(AmphionLiveQwen35ForCausalLM)
    torch.nn.Module.__init__(qwen35_shell)
    qwen35_shell.decode_embeds_buffer = None
    monkeypatch.setattr(qwen35_shell, "get_input_embeddings", lambda: embedding_layer)
    loaded = qwen35_shell.load_weights(sample_weights)
    assert seen_qwen35 == [
        "model.embed_tokens.weight",
        "model.norm.weight",
    ]
    assert "model.embed_tokens.weight" in loaded


def scalar_yield_reference(
    heads: DuplexHeads,
    hidden_state: torch.Tensor,
    encoder_frame: torch.Tensor,
    audio_history: torch.Tensor | None,
    is_text_frame: bool,
    readout: YieldReadoutMode,
    null_logit_penalty: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score one session without padding or batching its audio history."""
    audio_head = heads.audio_yield_head
    assert audio_head is not None
    audio_context, updated_history = audio_head.encode_audio(
        encoder_frame.reshape(1, 1, -1), audio_history
    )

    def score(hidden_state: torch.Tensor) -> torch.Tensor:
        residual = audio_head.score_audio_context(
            hidden_state.reshape(1, 1, -1), audio_context
        )
        control_logit = heads.control_head(hidden_state)[YIELD_CONTROL_SLOT]
        return control_logit + residual.reshape(())

    real_logit = score(hidden_state)
    if not is_text_frame or readout == "real":
        return real_logit, updated_history
    else:
        assert audio_head.null_hidden is not None
        null_logit = score(audio_head.null_hidden)
        selected_logit = (
            null_logit
            if readout == "null"
            else torch.maximum(real_logit, null_logit - null_logit_penalty)
        )
        return selected_logit, updated_history


@pytest.mark.parametrize("open_user_norm", [False, True])
@pytest.mark.parametrize("banded", [True, False])
def test_batched_fusion_and_yield_match_sequential_across_mixed_histories(
    open_user_norm: bool,
    banded: bool,
) -> None:
    """Batched UserChannelFusion and CausalAudioYieldHead must match per-session sequential calls with zero leakage."""
    torch.manual_seed(29)
    spec = AmphionLiveSpec(
        model_dir=Path("."),
        model_type="qwen3",
        hidden_size=32,
        vocab_size=128,
        pad_token_id=0,
        im_start_token_id=10,
        im_end_token_id=11,
        tool_open_token_id=12,
        tool_close_token_id=13,
        speech_delay_frames=1,
        user_frame_lag=1,
        encoder_dim=16,
        fusion_dim=16,
        fusion_window_frames=7,
        open_user_norm=open_user_norm,
        yield_audio=YieldAudioSpec(
            audio_dim=16,
            dim=16,
            window_frames=9,
            num_layers=2,
            num_heads=4,
            ffn_mult=2,
            null_hidden=True,
            banded=banded,
        ),
        fused_call_after_reply=True,
        header_frames=0,
        decode_preset=make_test_spec().decode_preset,
    )
    heads = DuplexHeads(
        hidden_size=spec.hidden_size,
        encoder_dim=spec.encoder_dim,
        fusion_dim=spec.fusion_dim,
        fusion_window_frames=spec.fusion_window_frames,
        open_user_norm=spec.open_user_norm,
        yield_audio=spec.yield_audio,
    ).eval()
    assert heads.audio_yield_head is not None
    with torch.no_grad():
        heads.fusion.residual_scale.fill_(0.3)
        heads.fusion.open_user_scale.fill_(0.2)
        if open_user_norm:
            heads.fusion.text_rms.fill_(0.75)
        else:
            pass
        heads.audio_yield_head.readout[-1].weight.uniform_(-0.2, 0.2)
        heads.audio_yield_head.readout[-1].bias.fill_(0.05)
        assert heads.audio_yield_head.null_hidden is not None
        heads.audio_yield_head.null_hidden.uniform_(-0.4, 0.4)

        fusion_histories: list[torch.Tensor | None] = [
            None,
            torch.randn(1, 2, 16),
            torch.randn(1, 5, 16),
            torch.randn(1, 6, 16),
        ]
        text_embeds = torch.randn(4, 1, 32)
        user_embeds = torch.randn(4, 1, 32)
        closed_mask = torch.tensor([[True], [False], [True], [False]])

        batched_fused, batched_proj = heads.fusion.forward_batched_histories(
            text_embeds, user_embeds, closed_mask, fusion_histories
        )
        for row_index in range(4):
            seq_fused, seq_proj = heads.fusion(
                text_embeds[row_index : row_index + 1],
                user_embeds[row_index : row_index + 1],
                closed_mask[row_index : row_index + 1],
                history=fusion_histories[row_index],
            )
            assert torch.allclose(
                batched_fused[row_index : row_index + 1],
                seq_fused,
                atol=1e-5,
                rtol=1e-5,
            )
            assert torch.allclose(
                batched_proj[row_index : row_index + 1], seq_proj, atol=1e-5, rtol=1e-5
            )

        # Perturbing another session must not alter session 0 fusion output.
        perturbed_user = user_embeds.clone()
        perturbed_user[1] += 50.0
        perturbed_fused, _ = heads.fusion.forward_batched_histories(
            text_embeds, perturbed_user, closed_mask, fusion_histories
        )
        assert torch.equal(batched_fused[0], perturbed_fused[0])

        yield_histories: list[torch.Tensor | None] = [
            None,
            torch.randn(1, 1, 16),
            torch.randn(1, 4, 16),
            torch.randn(1, 8, 16),
        ]
        hidden_states = torch.randn(4, 32)
        encoder_frames = torch.randn(4, 16)
        text_frames = [False, True, True, True]
        readouts: list[YieldReadoutMode] = ["real", "null", "either", "null"]
        penalties = [0.0, 0.0, 0.4, 0.0]

        batched_yield = heads.readout_yield_logits_batched(
            hidden_states,
            encoder_frames,
            audio_histories=yield_histories,
            text_frames=text_frames,
            readouts=readouts,
            null_logit_penalties=penalties,
        )
        for row_index in range(4):
            expected_logit, expected_history = scalar_yield_reference(
                heads,
                hidden_states[row_index],
                encoder_frames[row_index],
                yield_histories[row_index],
                text_frames[row_index],
                readouts[row_index],
                penalties[row_index],
            )
            torch.testing.assert_close(
                batched_yield.selected_logits[row_index],
                expected_logit,
                atol=1e-5,
                rtol=1e-5,
            )
            torch.testing.assert_close(
                batched_yield.audio_histories[row_index],
                expected_history,
                atol=1e-5,
                rtol=1e-5,
            )

        # Perturbing another session encoder frame must not alter session 0 yield logit.
        perturbed_encoders = encoder_frames.clone()
        perturbed_encoders[2] += 100.0
        perturbed_yield = heads.readout_yield_logits_batched(
            hidden_states,
            perturbed_encoders,
            audio_histories=yield_histories,
            text_frames=text_frames,
            readouts=readouts,
            null_logit_penalties=penalties,
        )
        assert torch.equal(
            batched_yield.selected_logits[0], perturbed_yield.selected_logits[0]
        )


def test_materialize_prefill_fusion_batch_matches_single_session() -> None:
    """Batched prefill materialization across active sessions must match per-session execution."""
    torch.manual_seed(37)
    spec = make_test_spec(hidden_size=32, encoder_dim=16)
    tokenizer = MinimalChatTokenizer(bos_token_id=0)
    layout = make_test_layout(tokenizer)
    model = MinimalBackboneDouble(vocab_size=128, hidden_size=32)
    heads = DuplexHeads(
        hidden_size=spec.hidden_size,
        encoder_dim=spec.encoder_dim,
        fusion_dim=spec.fusion_dim,
        fusion_window_frames=spec.fusion_window_frames,
        open_user_norm=spec.open_user_norm,
        yield_audio=spec.yield_audio,
    ).eval()
    with torch.no_grad():
        heads.fusion.residual_scale.fill_(0.25)
        heads.fusion.open_user_scale.fill_(0.15)

    adapter_batch = AmphionLiveThinkerAdapter(
        model,
        heads,
        spec=spec,
        layout=layout,
        tokenizer=tokenizer,
        context_length=1024,
        default_idle_pause=False,
        context_window=WINDOW_OFF,
        rotary_embedding=None,
    )
    adapter_solo = AmphionLiveThinkerAdapter(
        model,
        heads,
        spec=spec,
        layout=layout,
        tokenizer=tokenizer,
        context_length=1024,
        default_idle_pause=False,
        context_window=WINDOW_OFF,
        rotary_embedding=None,
    )
    sids = [
        SessionIdentity("sess-0"),
        SessionIdentity("sess-1"),
        SessionIdentity("sess-2"),
    ]
    for sid in sids:
        adapter_batch.open(sid, OmniRequest(inputs=None, params={"mode": "qa"}))
        adapter_solo.open(sid, OmniRequest(inputs=None, params={"mode": "qa"}))

    frames = torch.randn(3, 4, 16)
    for step_index in range(4):
        batch_units = []
        for sess_idx, sid in enumerate(sids):
            chunk = TimedChunk(
                "audio",
                step_index * 80.0,
                80.0,
                step_index,
                b"",
                format="pcm16",
                eos=False,
            )
            payload_data = {
                "encoder_frame": frames[sess_idx, step_index],
                "block_rms": 0.001,
                "is_listening_speech": False,
                "is_talking_over_speech": False,
                "frame_index": step_index,
                "insert": None,
                "eos": False,
                "micro_timings": {},
            }
            if step_index == 2 and sess_idx == 1:
                adapter_batch.states[sid].yield_consumed = True
                adapter_solo.states[sid].yield_consumed = True
            else:
                pass
            unit_b = adapter_batch.build(
                sid,
                chunk,
                StagePayload(
                    f"b-{sess_idx}-{step_index}", OmniRequest(None), dict(payload_data)
                ),
            )
            batch_units.append(unit_b)
            unit_s = adapter_solo.build(
                sid,
                chunk,
                StagePayload(
                    f"s-{sess_idx}-{step_index}", OmniRequest(None), dict(payload_data)
                ),
            )
            materialize_prefill_fusion_batch(
                [unit_s],
                embed_layer=model.get_input_embeddings(),
                heads=heads,
                pad_token_id=spec.pad_token_id,
                fusion_history_len=adapter_solo.fusion_history_len,
            )
        materialize_prefill_fusion_batch(
            batch_units,
            embed_layer=model.get_input_embeddings(),
            heads=heads,
            pad_token_id=spec.pad_token_id,
            fusion_history_len=adapter_batch.fusion_history_len,
        )
        for sid in sids:
            state_b = adapter_batch.states[sid]
            state_s = adapter_solo.states[sid]
            assert state_b.position_count == state_s.position_count
            assert torch.allclose(
                torch.cat(slice_fusion_suffix(state_b, 0, state_b.position_count)),
                torch.cat(slice_fusion_suffix(state_s, 0, state_s.position_count)),
                atol=1e-5,
                rtol=1e-5,
            )


def test_open_prefix_and_burst_rows_match_unsplit_session() -> None:
    """The split prompt preserves positions, fusion inputs and the audio carrier across burst steps."""
    spec = replace(make_test_spec(), model_type="qwen3_5_text")
    tokenizer = MinimalChatTokenizer(bos_token_id=0)
    model = MinimalBackboneDouble(vocab_size=128, hidden_size=32)
    heads = DuplexHeads(
        hidden_size=spec.hidden_size,
        encoder_dim=spec.encoder_dim,
        fusion_dim=spec.fusion_dim,
        fusion_window_frames=spec.fusion_window_frames,
        open_user_norm=True,
        yield_audio=spec.yield_audio,
    ).eval()
    with torch.no_grad():
        heads.fusion.residual_scale.fill_(0.3)
    adapter = AmphionLiveThinkerAdapter(
        model,
        heads,
        spec=spec,
        layout=make_test_layout(tokenizer),
        tokenizer=tokenizer,
        context_length=1024,
        default_idle_pause=False,
        context_window=WINDOW_OFF,
        rotary_embedding=None,
    )
    reference, split = SessionIdentity("reference"), SessionIdentity("split")
    request = OmniRequest(None, params={"system_ids": [7, 4, 8]})
    adapter.open(reference, request)
    opening = adapter.open(split, request)
    assert opening is not None
    prefix = adapter.build(split, opening, StagePayload("open", request, None))
    assert adapter.result(split, prefix).data == {"opened": True}
    assert adapter.states[split].frame_index == 0
    audio = TimedChunk("audio", 0, 80, 0, b"")
    payload = StagePayload(
        "frame", request, {"encoder_frame": torch.randn(spec.encoder_dim)}
    )
    units = [adapter.build(identity, audio, payload) for identity in (reference, split)]
    assert list(units[0].req.origin_input_ids) == [
        *prefix.req.origin_input_ids,
        prefix.next_decode_input_token_id,
        *units[1].req.origin_input_ids,
    ]
    for unit in units:
        materialize_prefill_fusion_batch(
            [unit],
            embed_layer=model.embeddings,
            heads=heads,
            pad_token_id=spec.pad_token_id,
            fusion_history_len=adapter.fusion_history_len,
        )
    baseline, state = adapter.states[reference], adapter.states[split]
    assert baseline.position_count == state.position_count == 4
    assert torch.equal(
        torch.cat(slice_fusion_suffix(state, 0, state.position_count)),
        torch.cat(slice_fusion_suffix(baseline, 0, baseline.position_count)),
    )
    assert torch.equal(state.fusion_history, baseline.fusion_history)
    assert len(slice_fusion_suffix(state, 3, 1)[0]) == 1
    runner = AmphionLiveThinkerRunner.__new__(AmphionLiveThinkerRunner)
    runner.embedding_layer = Mock(return_value=model.embeddings)
    runner.backbone_model = Mock()
    runner.heads = heads
    runner.fusion_history_len = adapter.fusion_history_len
    history = baseline.fusion_history
    with torch.inference_mode():
        for token in [4, 12, 3, 15]:
            ids = torch.tensor([token])
            embeddings = model.embeddings(ids[:, None])
            expected, projected = heads.fusion.forward_batched_histories(
                embeddings,
                torch.zeros_like(embeddings),
                torch.zeros((1, 1), dtype=torch.bool),
                [history],
            )
            units[1].next_decode_input_token_id = token
            runner.before_decode(Mock(), Mock(), [Mock(data=units[1])])
            history = torch.cat([history, projected], dim=1)[
                :, -adapter.fusion_history_len :
            ]
            assert torch.equal(state.in_flight_fusion_rows[-1], expected[0])
            assert torch.equal(state.fusion_history, history)
    adapter.close(split)
    assert split not in adapter.states


def test_engine_builder_prefill_cuda_graph_policy() -> None:
    """Engine builder toggles prefill CUDA graph for dense Qwen3 and falls back on hybrid Qwen3.5."""
    dense_spec = make_test_spec()
    hybrid_spec = AmphionLiveSpec(
        model_dir=Path("."),
        model_type="qwen3_5_text",
        hidden_size=32,
        vocab_size=128,
        pad_token_id=0,
        im_start_token_id=10,
        im_end_token_id=11,
        tool_open_token_id=12,
        tool_close_token_id=13,
        speech_delay_frames=1,
        user_frame_lag=1,
        encoder_dim=16,
        fusion_dim=16,
        fusion_window_frames=7,
        open_user_norm=False,
        yield_audio=dense_spec.yield_audio,
        fused_call_after_reply=True,
        header_frames=0,
        decode_preset=dense_spec.decode_preset,
    )
    assert build_prefill_token_buckets(1) == [1, 25]
    assert build_prefill_token_buckets(10) == [1, 2, 4, 8, 10, 25, 50]

    dense_on = AmphionLiveThinkerEngineBuilder(
        dense_spec,
        max_open_sessions=16,
        enable_prefill_cuda_graph=True,
        context_window=WINDOW_OFF,
    ).generation_defaults(dtype="bfloat16")
    assert dense_on["disable_cuda_graph"] is False
    # An unwindowed pool must stay within the 4B memory fraction instead of reserving context_length per session.
    assert dense_on["max_total_tokens"] == 16 * 4096
    assert dense_on["cuda_graph_backend_prefill"] == "breakable"
    assert dense_on["cuda_graph_bs_prefill"] == [1, 2, 4, 8, 12, 16, 25, 50]

    dense_off = AmphionLiveThinkerEngineBuilder(
        dense_spec,
        max_open_sessions=16,
        enable_prefill_cuda_graph=False,
        context_window=WINDOW_OFF,
    ).generation_defaults(dtype="bfloat16")
    assert dense_off["disable_cuda_graph"] is True
    assert dense_off["cuda_graph_backend_prefill"] == "disabled"

    hybrid_builder = AmphionLiveThinkerEngineBuilder(
        hybrid_spec,
        max_open_sessions=8,
        enable_prefill_cuda_graph=True,
        context_window=WINDOW_OFF,
    )
    hybrid_on = hybrid_builder.generation_defaults(dtype="bfloat16")
    assert hybrid_on["disable_cuda_graph"] is False
    assert hybrid_on["cuda_graph_backend_prefill"] == "disabled"
    assert hybrid_on["max_running_requests"] == 12
    assert "cuda_graph_bs_prefill" not in hybrid_on

    for operator_overrides, expected_buckets in (
        ({}, [1, 2, 3, 4, 6, 8, 12]),
        ({"cuda_graph_max_bs": 14}, [1, 2, 3, 4, 6, 8, 12, 14]),
        ({"cuda_graph_bs": [1, 5, 12]}, [1, 5, 12]),
        ({"cuda_graph_bs": [1, 5]}, [1, 5]),
    ):
        hybrid_builder.server_args_overrides = operator_overrides
        merged = build_generation_batch_overrides(
            server_args_overrides=operator_overrides,
            **hybrid_builder.generation_defaults(dtype="bfloat16"),
        )
        hybrid_builder.adjust_overrides(merged)
        assert merged["cuda_graph_bs"] == expected_buckets

    # High-concurrency (>64 slots) bucket generation and dynamic buffer sizing.
    large_buckets = build_hybrid_decode_cuda_graph_bs(68)
    assert large_buckets[-1] == 68
    assert 64 in large_buckets

    hybrid_off = AmphionLiveThinkerEngineBuilder(
        hybrid_spec,
        max_open_sessions=8,
        enable_prefill_cuda_graph=False,
        context_window=WINDOW_OFF,
    ).generation_defaults(dtype="bfloat16")
    assert hybrid_off["disable_cuda_graph"] is True
    assert hybrid_off["cuda_graph_backend_prefill"] == "disabled"
    assert "cuda_graph_bs" not in hybrid_off


def test_adapter_dynamic_prefill_coalescing_tracks_active_sessions() -> None:
    """Thinker coalescing stays off at N<=1 and tracks active non-paused sessions at N>=2."""
    spec = make_test_spec(hidden_size=32, encoder_dim=16)
    tokenizer = MinimalChatTokenizer(bos_token_id=0)
    layout = make_test_layout(tokenizer)
    model = MinimalBackboneDouble(vocab_size=128, hidden_size=32)
    heads = DuplexHeads(
        hidden_size=spec.hidden_size,
        encoder_dim=spec.encoder_dim,
        fusion_dim=spec.fusion_dim,
        fusion_window_frames=spec.fusion_window_frames,
        open_user_norm=spec.open_user_norm,
        yield_audio=spec.yield_audio,
    ).eval()
    adapter = AmphionLiveThinkerAdapter(
        model,
        heads,
        spec=spec,
        layout=layout,
        tokenizer=tokenizer,
        context_length=1024,
        default_idle_pause=False,
        context_window=WINDOW_OFF,
        rotary_embedding=None,
        prefill_coalesce_wait_ms=10.0,
    )

    class FakeCoalesceScheduler:
        def __init__(self) -> None:
            self.prefill_coalesce_requests: int = 0

    fake_scheduler = FakeCoalesceScheduler()
    adapter.bind_scheduler(fake_scheduler)
    assert fake_scheduler.prefill_coalesce_requests == 0

    sid_a = SessionIdentity("coal-a")
    sid_b = SessionIdentity("coal-b")
    sid_c = SessionIdentity("coal-c")
    adapter.open(sid_a, OmniRequest(inputs=None, params={"mode": "qa"}))
    assert fake_scheduler.prefill_coalesce_requests == 0
    adapter.open(sid_b, OmniRequest(inputs=None, params={"mode": "qa"}))
    assert fake_scheduler.prefill_coalesce_requests == 2
    adapter.open(sid_c, OmniRequest(inputs=None, params={"mode": "qa"}))
    assert fake_scheduler.prefill_coalesce_requests == 3

    adapter.states[sid_c].is_idle_paused = True
    adapter.sync_coalesce_target()
    assert fake_scheduler.prefill_coalesce_requests == 2

    adapter.close(sid_b)
    assert fake_scheduler.prefill_coalesce_requests == 0
    adapter.close(sid_a)
    adapter.close(sid_c)
    assert fake_scheduler.prefill_coalesce_requests == 0


def test_hybrid_single_token_prefill_routes_through_decode_cuda_graph() -> None:
    """1-token hybrid EXTEND steps with prefix > 0 route via DECODE CUDA graph."""
    assert build_hybrid_decode_cuda_graph_bs(1) == [1]
    assert build_hybrid_decode_cuda_graph_bs(8) == [1, 2, 3, 4, 6, 8]

    dense_spec = make_test_spec(hidden_size=16, encoder_dim=8)
    spec = AmphionLiveSpec(
        model_dir=Path("."),
        model_type="qwen3_5_text",
        hidden_size=16,
        vocab_size=128,
        pad_token_id=0,
        im_start_token_id=10,
        im_end_token_id=11,
        tool_open_token_id=12,
        tool_close_token_id=13,
        speech_delay_frames=1,
        user_frame_lag=1,
        encoder_dim=8,
        fusion_dim=8,
        fusion_window_frames=7,
        open_user_norm=False,
        yield_audio=dense_spec.yield_audio,
        fused_call_after_reply=True,
        header_frames=0,
        decode_preset=dense_spec.decode_preset,
    )
    assert spec.is_hybrid_backbone

    class StubHybridModel(AmphionLiveQwen35ForCausalLM):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self.embed: torch.nn.Embedding = torch.nn.Embedding(32, 16)
            self.pending_decode_embeds = None
            self.decode_embeds_buffer = None

        def get_input_embeddings(self) -> torch.nn.Embedding:
            return self.embed

    model = StubHybridModel()
    embedding_buffer = model.ensure_decode_embeds_buffer(8)
    assert embedding_buffer.shape == (8, 16)

    captured_batches: list[ForwardBatch] = []

    def forward_batch_generation(forward_batch: ForwardBatch) -> GenerationBatchResult:
        captured_batches.append(forward_batch)
        return GenerationBatchResult(can_run_cuda_graph=True)

    runner = AmphionLiveThinkerRunner.__new__(AmphionLiveThinkerRunner)
    runner.spec = spec
    runner.tp_worker = Mock()
    runner.tp_worker.model_runner.decode_cuda_graph_runner = None
    runner.tp_worker.forward_batch_generation.side_effect = forward_batch_generation
    runner.model = model
    runner.last_prefill_input_embeds = torch.full((2, 16), 3.5)
    runner.hybrid_single_token_graph_hits = 0

    def make_forward_batch(
        extension_lengths: list[int],
        prefix_lengths: list[int],
        mamba_clear_indices: torch.Tensor | None = None,
    ) -> ForwardBatch:
        batch_size = len(extension_lengths)
        sequence_lengths = [
            prefix + extension
            for prefix, extension in zip(prefix_lengths, extension_lengths, strict=True)
        ]
        return ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=batch_size,
            input_ids=torch.zeros(sum(extension_lengths), dtype=torch.int64),
            req_pool_indices=torch.arange(batch_size, dtype=torch.int64),
            seq_lens=torch.tensor(sequence_lengths, dtype=torch.int64),
            out_cache_loc=torch.arange(sum(extension_lengths), dtype=torch.int64),
            seq_lens_sum=sum(sequence_lengths),
            positions=torch.cat(
                [
                    torch.arange(prefix, end)
                    for prefix, end in zip(
                        prefix_lengths, sequence_lengths, strict=True
                    )
                ]
            ),
            extend_seq_lens_cpu=extension_lengths,
            extend_prefix_lens_cpu=prefix_lengths,
            mamba_clear_indices=mamba_clear_indices,
        )

    schedule_batch = Mock(spec=ScheduleBatch)
    replay_batch = make_forward_batch([1, 1], [10, 5])
    assert runner.custom_prefill_forward(replay_batch, schedule_batch, []) is None
    runner.tp_worker.model_runner.decode_cuda_graph_runner = Mock(max_bs=8)

    first_frame_batch = make_forward_batch([1, 1], [0, 5])
    assert runner.custom_prefill_forward(first_frame_batch, schedule_batch, []) is None

    multi_token_batch = make_forward_batch([4, 1], [10, 5])
    assert runner.custom_prefill_forward(multi_token_batch, schedule_batch, []) is None

    cache_clear_batch = make_forward_batch([1, 1], [10, 5], torch.tensor([0]))
    assert runner.custom_prefill_forward(cache_clear_batch, schedule_batch, []) is None

    result = runner.custom_prefill_forward(replay_batch, schedule_batch, [])
    assert result is not None
    assert result.can_run_cuda_graph is True
    assert runner.hybrid_single_token_graph_hits == 1
    assert len(captured_batches) == 1
    assert captured_batches[0].forward_mode == ForwardMode.DECODE
    assert captured_batches[0].extend_seq_lens_cpu is None
    assert torch.allclose(model.decode_embeds_buffer[:2], torch.full((2, 16), 3.5))
    assert model.pending_decode_embeds is model.decode_embeds_buffer


def test_frame_logits_do_not_skip_header_or_duplicate_tool_open() -> None:
    """An opening frame used to consume its first burst step before the next forward."""
    adapter = make_session_adapter()
    spec = adapter.spec
    runner = AmphionLiveThinkerRunner.__new__(AmphionLiveThinkerRunner)
    runner.model = Mock(spec=AmphionLiveQwen35ForCausalLM)
    runner.spec = spec
    runner.header_tail = [20, 21, 22, 23]
    runner.forward_start_time = 0.0
    runner.heads = Mock()
    runner.heads.readout_yield_logits_batched.return_value = Mock(
        selected_logits=torch.full((3,), -100.0), audio_histories=[None] * 3
    )
    units: list[AmphionLiveUnitRequestData] = []
    requests: list[SchedulerRequest] = []
    for name in ("natural", "existing", "forced", "tool"):
        identity = SessionIdentity(name)
        adapter.open(identity, OmniRequest(None, params={"system_ids": [0]}))
        unit = AmphionLiveUnitRequestData(
            session_state=adapter.states[identity],
            encoder_frame=torch.zeros(spec.encoder_dim),
            frame_index=2,
        )
        units.append(unit)
        requests.append(SchedulerRequest(name, data=unit))
    natural, existing, forced, tool = units
    existing.phase = "header_burst"
    existing.next_decode_input_token_id = spec.im_start_token_id
    assert forced.session_state is not None
    forced.session_state.force_reply_frames = 1
    forced.session_state.force_voice_blocks = (
        forced.session_state.force_min_speech_blocks
    )
    forced.session_state.force_last_voice_frame = 1
    logits = torch.zeros(4, spec.vocab_size)
    logits[0, spec.im_start_token_id] = 10
    logits[2, spec.pad_token_id] = 10
    logits[3, spec.tool_open_token_id] = 10
    sampled = runner.sample_next_token_ids(
        LogitsProcessorOutput(
            next_token_logits=logits, hidden_states=torch.zeros(4, spec.hidden_size)
        ),
        Mock(spec=ForwardBatch),
        None,
        requests,
    )
    assert sampled.tolist() == [
        spec.im_start_token_id,
        runner.header_tail[0],
        spec.im_start_token_id,
        spec.tool_open_token_id,
    ]
    assert not natural.force_start and forced.force_start
    for opening in (natural, forced):
        assert opening.phase == "header_burst" and opening.header_step_index == 0
        assert opening.next_decode_input_token_id == spec.im_start_token_id
    assert existing.header_step_index == 1
    assert tool.phase == "tool_burst"
    assert tool.tool_call_tokens == [spec.tool_open_token_id]
    assert tool.next_decode_input_token_id == spec.tool_open_token_id

    # Forced header IDs must be reportable without reading device logits.
    header_ids = runner.sample_next_token_ids(
        LogitsProcessorOutput(
            next_token_logits=torch.empty(1, spec.vocab_size, device="meta")
        ),
        Mock(spec=ForwardBatch),
        None,
        [requests[1]],
    )
    assert header_ids.tolist() == [runner.header_tail[1]]


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.accelerator)]
)
@torch.inference_mode()
def test_header_fusion_matches_token_decode_exactly(device: str) -> None:
    if device == "cuda":
        require_cuda()
    else:
        pass
    torch.manual_seed(37)
    adapter = make_session_adapter()
    identity = SessionIdentity("header")
    adapter.open(identity, OmniRequest(None, params={"system_ids": [1]}))
    state = adapter.states[identity]
    runner = AmphionLiveThinkerRunner.__new__(AmphionLiveThinkerRunner)
    runner.spec = adapter.spec
    runner.header_tail = [20, 21, 22, 23]
    runner.decision_with_word = True
    runner.fusion_history_len = 36
    runner.heads = Mock()
    fusion = UserChannelFusion(128, dim=64, window_frames=37).eval().to(device)
    fusion.residual_scale.fill_(0.3)
    runner.heads.fusion = fusion
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    embeddings = torch.nn.Embedding(32, 128, device=device, dtype=dtype)
    runner.embedding_layer = Mock(return_value=embeddings)
    runner.backbone_model = Mock()
    runner.capture_header_fusion()
    for length in (3, 36):
        history = torch.randn(1, length, fusion.dim, device=device, dtype=dtype)
        state.fusion_history = history
        unit = AmphionLiveUnitRequestData(session_state=state)
        runner.step_frame_phase(unit, state, adapter.spec.im_start_token_id, 0.0)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            for token in [adapter.spec.im_start_token_id, *runner.header_tail]:
                text = embeddings(torch.tensor([[token]], device=device))
                projected = fusion.carrier_proj(text)
                window = torch.cat([history, projected], dim=1)
                residual = fusion.run_window(
                    window,
                    output_tokens=1,
                    left_pad_frames=fusion.window_frames - window.shape[1],
                )
                expected = text + fusion.residual_scale * fusion.up_proj(
                    fusion.norm(residual)
                )
                history = window[:, -runner.fusion_history_len :]
                runner.before_decode(
                    Mock(), Mock(), [SchedulerRequest("header", data=unit)]
                )
                actual = runner.backbone_model().set_decode_input_embeds.call_args.args[
                    0
                ]
                assert torch.equal(actual, expected[0])
                if unit.phase == "header_burst":
                    runner.step_header_burst_phase(unit, state)
                else:
                    pass
        assert torch.equal(state.fusion_history, history)
        assert unit.phase == "decision_word"
    assert state.position_count == 10


@pytest.mark.parametrize(
    "ending",
    [
        "word",
        "yield",
        "empty",
        "tool",
        "idle_tool",
        "eos",
        "abort",
        "close",
        "last",
        "zero_delay",
    ],
)
def test_opening_continuation_orders_next_append(ending: str) -> None:
    adapter = make_session_adapter()
    if ending == "zero_delay":
        adapter.spec = replace(adapter.spec, speech_delay_frames=0)
    else:
        pass
    identity = SessionIdentity("opening")
    adapter.open(identity, OmniRequest(None, params={"system_ids": [1]}))
    state = adapter.states[identity]
    runner = AmphionLiveThinkerRunner.__new__(AmphionLiveThinkerRunner)
    runner.spec = adapter.spec
    runner.tokenizer = adapter.tokenizer
    runner.layout = adapter.layout
    runner.header_tail = [20, 21, 22, 23]
    runner.decision_with_word = True
    scheduler = ar_session_scheduler()
    bridge = ARSessionBridge(scheduler, adapter)
    scheduler.session_bridge = bridge
    bridge.sessions[identity.id] = BridgeSession(session_identity=identity)

    def frame_payload(index: int, eos: bool) -> StagePayload:
        empty = index == 1 and eos
        chunk = TimedChunk("audio", index * 80, 0 if empty else 80, index, b"", eos=eos)
        operation = SessionOperation("append", identity, ("thinker", "talker"), chunk)
        request = OmniRequest(
            None, metadata={SESSION_METADATA_KEY: operation.to_dict()}
        )
        return StagePayload(
            str(index),
            request,
            {
                "encoder_frame": (
                    None if empty else torch.zeros(adapter.spec.encoder_dim)
                ),
                "eos": eos,
                "frame_index": -1 if empty else index,
            },
        )

    first = frame_payload(0, ending == "last")
    assert scheduler.route_session_input(first)
    unit = adapter.build(identity, bridge.sessions[identity.id].unit.chunk, first)
    runner.step_frame_phase(unit, state, adapter.spec.im_start_token_id, 0.0)
    batch = Mock(spec=ScheduleBatch, forward_mode=ForwardMode.DECODE)
    scheduled = SchedulerOutput([SchedulerRequest("0", data=unit)], batch)
    outputs = ModelRunnerOutput(outputs={"0": RequestOutput("0")})
    scheduler.emit_stream_output(scheduled, outputs)
    synchronous = ending in ("last", "zero_delay")
    if synchronous:
        assert scheduler.outbox.empty()
    else:
        message = scheduler.outbox.get_nowait()
        assert message.type == "result" and not message.data.data["reply_started"]
        second = frame_payload(1, ending == "eos")
        assert not scheduler.route_session_input(second)
        assert not scheduler.take_deferred_request_payloads()
        if ending in ("abort", "close"):
            if ending == "close":
                bridge.close_session(bridge.sessions[identity.id])
                assert identity not in adapter.states
            else:
                bridge.cancel("0")
                assert state.deferred_opening is None
            assert "1" in scheduler.aborted_request_ids
            assert not scheduler.deferred_request_payloads
            assert not scheduler.take_deferred_request_payloads()
            assert not bridge.units_by_request_id and scheduler.outbox.empty()
            return
        else:
            pass
    for token in runner.header_tail:
        assert runner.step_header_burst_phase(unit, state) == token
        scheduler.emit_stream_output(scheduled, outputs)
    assert scheduler.outbox.empty()
    token_id = {
        "empty": adapter.spec.im_end_token_id,
        "tool": adapter.spec.tool_open_token_id,
        "idle_tool": adapter.spec.tool_open_token_id,
    }.get(ending, 31)
    logits = torch.zeros(adapter.spec.vocab_size)
    logits[token_id] = 1.0
    runner.step_decision_word_phase(unit, state, logits)
    if ending in ("tool", "idle_tool"):
        runner.tokenizer = Mock()
        runner.tokenizer.decode.return_value = (
            "<tool_call><function=delegate></function></tool_call>"
        )
        logits[adapter.spec.tool_close_token_id] = 2.0
        runner.step_tool_burst_phase(unit, state, logits)
        state.is_open = False
        runner.finalize_frame_transition(unit, state, adapter.spec.im_end_token_id)
    else:
        assert state.prev_token_id == token_id
    if synchronous:
        frame = adapter.result(identity, unit).data
        assert frame["reply_started"] and frame["reply_text_delta"] == "t31"
        assert frame["reply_finished"] == (ending == "last")
        return
    else:
        adapter.finish_continuation(unit)
        bridge.complete("0", unit)
    assert scheduler.take_deferred_request_payloads() == [second]
    if ending == "idle_tool":
        state.quiet_frames_since_reply = IDLE_PAUSE_QUIET_FRAMES
    else:
        pass
    if ending == "eos":
        assert not scheduler.route_session_input(second)
        frame = scheduler.outbox.get_nowait().data.data
        assert frame["eos"] and frame["reply_started"] and frame["reply_finished"]
        assert frame["frame_index"] == 1
        assert frame["reply_text_delta"] == "t31"
        return
    else:
        assert scheduler.route_session_input(second)
    following = adapter.build(identity, bridge.sessions[identity.id].unit.chunk, second)
    if ending == "yield":
        state.force_yield_blocks = 1
        state.block_talking_over[0] = True
    else:
        pass
    runner.step_frame_phase(
        following, state, 32 if ending == "word" else adapter.spec.pad_token_id, 0.0
    )
    frame = adapter.result(identity, following).data
    assert state.deferred_opening is None and frame["frame_index"] == 1
    if ending in ("tool", "idle_tool"):
        assert (
            not frame["reply_started"] and frame["tool_calls"][0]["name"] == "delegate"
        )
    else:
        assert frame["reply_started"] and frame["reply_id"] == 1
        assert (
            frame["frame_index"] + frame["speech_delay_frames"]
            == adapter.spec.speech_delay_frames
        )
        if ending == "empty":
            assert frame["reply_finished"] and not frame["reply_text_delta"]
        elif ending == "yield":
            assert frame["yield_fired"] and frame["reply_done_reason"] == "yield"
        else:
            assert frame["reply_text_delta"] == frame["reply_text"] == "t31 t32"


def test_post_im_end_talker_speaking_keeps_yield_window_open() -> None:
    """Yield evaluation stays active past im_end while Stage 2 Talker is still speaking."""
    spec = make_test_spec(hidden_size=32, encoder_dim=16)
    tokenizer = MinimalChatTokenizer(bos_token_id=0)
    layout = make_test_layout(tokenizer)
    model = MinimalBackboneDouble(vocab_size=128, hidden_size=32)
    heads = DuplexHeads(
        hidden_size=spec.hidden_size,
        encoder_dim=spec.encoder_dim,
        fusion_dim=spec.fusion_dim,
        fusion_window_frames=spec.fusion_window_frames,
        open_user_norm=spec.open_user_norm,
        yield_audio=spec.yield_audio,
    ).eval()
    adapter = AmphionLiveThinkerAdapter(
        model,
        heads,
        spec=spec,
        layout=layout,
        tokenizer=tokenizer,
        context_length=1024,
        default_idle_pause=False,
        context_window=WINDOW_OFF,
        rotary_embedding=None,
    )
    runner = AmphionLiveThinkerRunner.__new__(AmphionLiveThinkerRunner)
    runner.spec = spec
    runner.heads = heads
    runner.layout = layout
    runner.tokenizer = tokenizer
    runner.header_tail = (
        list(layout.header_ids[1:]) if spec.header_frames in (0, 1) else []
    )
    runner.decision_with_word = spec.header_frames == 0
    runner.header_last_token_id = layout.header_ids[-1]
    runner.fusion_history_len = max(0, spec.fusion_window_frames - 1)
    sid = SessionIdentity("post-im-end-yield")
    adapter.open(sid, OmniRequest(inputs=None, params={"mode": "qa"}))
    state = adapter.states[sid]
    state.active_reply = ActiveReplyState(
        reply_id=1,
        start_frame=2,
        token_ids=[10],
        text_finished=False,
        speech_pending=False,
    )
    state.frame_index = 4
    state.block_listening = [False, False, True, True, True, True, True]
    state.block_talking_over = [False, False, True, True, True, True, True]

    # Protocol layer notifies Stage 1 that Stage 2 Talker started playing reply 1.
    adapter.control(
        sid,
        TimedChunk(
            modality="control",
            t_start_ms=320.0,
            duration_ms=0.0,
            seq=10,
            payload={
                "type": TALKER_SPEAKING_CONTROL_TYPE,
                "talker_speaking": True,
                "reply_id": 1,
            },
            format=TALKER_SPEAKING_CONTROL_FORMAT,
            eos=False,
        ),
    )
    assert state.talker_speaking

    # Thinker finishes text with im_end while Talker is still playing audio.
    im_end_unit = AmphionLiveUnitRequestData(
        session_state=state,
        frame_index=4,
        is_closed_slot=False,
        yield_consumed=False,
    )
    runner.step_frame_phase(im_end_unit, state, spec.im_end_token_id, yield_prob=0.0)
    assert im_end_unit.reply_finished
    assert im_end_unit.reply_done_reason == "eos"
    assert state.active_reply is not None
    assert state.active_reply.text_finished
    assert state.is_reply_speaking()

    # After im_end, user barges in during Talker playback -> yield must fire.
    barge_unit = AmphionLiveUnitRequestData(
        session_state=state,
        frame_index=5,
        is_closed_slot=True,
        yield_consumed=False,
    )
    runner.step_frame_phase(barge_unit, state, spec.pad_token_id, yield_prob=0.08)
    assert barge_unit.yield_fired
    assert barge_unit.reply_id == 1
    assert barge_unit.reply_finished
    assert barge_unit.reply_done_reason == "yield"
    assert state.active_reply is None
    assert state.yield_consumed
    assert not state.talker_speaking
    assert 1 in state.yielded_reply_ids


def test_talker_speaking_false_retires_finished_reply_and_preserves_newer_reply() -> (
    None
):
    """Talker-done control retires only the matching finished reply and keeps Thinker-only parity."""
    spec = make_test_spec(hidden_size=32, encoder_dim=16)
    tokenizer = MinimalChatTokenizer(bos_token_id=0)
    layout = make_test_layout(tokenizer)
    model = MinimalBackboneDouble(vocab_size=128, hidden_size=32)
    heads = DuplexHeads(
        hidden_size=spec.hidden_size,
        encoder_dim=spec.encoder_dim,
        fusion_dim=spec.fusion_dim,
        fusion_window_frames=spec.fusion_window_frames,
        open_user_norm=spec.open_user_norm,
        yield_audio=spec.yield_audio,
    ).eval()
    adapter = AmphionLiveThinkerAdapter(
        model,
        heads,
        spec=spec,
        layout=layout,
        tokenizer=tokenizer,
        context_length=1024,
        default_idle_pause=False,
        context_window=WINDOW_OFF,
        rotary_embedding=None,
    )
    runner = AmphionLiveThinkerRunner.__new__(AmphionLiveThinkerRunner)
    runner.spec = spec
    runner.heads = heads
    runner.layout = layout
    runner.tokenizer = tokenizer
    runner.header_tail = (
        list(layout.header_ids[1:]) if spec.header_frames in (0, 1) else []
    )
    runner.decision_with_word = spec.header_frames == 0
    runner.header_last_token_id = layout.header_ids[-1]
    runner.fusion_history_len = max(0, spec.fusion_window_frames - 1)
    sid = SessionIdentity("talker-speaking-retire")
    adapter.open(sid, OmniRequest(inputs=None, params={"mode": "qa"}))
    state = adapter.states[sid]
    state.block_listening = [True] * 10
    state.block_talking_over = [True] * 10

    # Thinker-only mode (talker_speaking never set True): im_end closes active_reply immediately.
    state.active_reply = ActiveReplyState(
        reply_id=1, start_frame=1, token_ids=[10], speech_pending=False
    )
    state.frame_index = 2
    solo_unit = AmphionLiveUnitRequestData(
        session_state=state,
        frame_index=2,
        is_closed_slot=False,
        yield_consumed=False,
    )
    runner.step_frame_phase(solo_unit, state, spec.im_end_token_id, yield_prob=0.0)
    assert state.active_reply is None

    # Full pipeline: talker_speaking=False with matching reply_id retires finished reply.
    state.active_reply = ActiveReplyState(
        reply_id=2,
        start_frame=3,
        token_ids=[10],
        text_finished=True,
        speech_pending=False,
    )
    state.update_talker_speaking(True, reply_id=2)
    assert state.is_reply_speaking()
    # Stale False for reply 1 must not retire reply 2.
    adapter.control(
        sid,
        TimedChunk(
            modality="control",
            t_start_ms=400.0,
            duration_ms=0.0,
            seq=11,
            payload={
                "type": TALKER_SPEAKING_CONTROL_TYPE,
                "talker_speaking": False,
                "reply_id": 1,
            },
            format=TALKER_SPEAKING_CONTROL_FORMAT,
            eos=False,
        ),
    )
    assert state.active_reply is not None
    assert state.active_reply.reply_id == 2
    assert state.talker_speaking
    assert state.is_reply_speaking()
    # Matching False for reply 2 retires it and blocks further yield firing.
    adapter.control(
        sid,
        TimedChunk(
            modality="control",
            t_start_ms=480.0,
            duration_ms=0.0,
            seq=12,
            payload={
                "type": TALKER_SPEAKING_CONTROL_TYPE,
                "talker_speaking": False,
                "reply_id": 2,
            },
            format=TALKER_SPEAKING_CONTROL_FORMAT,
            eos=False,
        ),
    )
    assert state.active_reply is None
    assert not state.is_reply_speaking()
    after_done_unit = AmphionLiveUnitRequestData(
        session_state=state,
        frame_index=5,
        is_closed_slot=True,
        yield_consumed=False,
    )
    runner.step_frame_phase(after_done_unit, state, spec.pad_token_id, yield_prob=0.9)
    assert not after_done_unit.yield_fired


def send_scheduler_request(
    scheduler: OmniScheduler[AmphionLiveUnitRequestData],
    request_id: str,
    payload: StagePayload,
    *,
    timeout_s: float = 90.0,
) -> StagePayload:
    scheduler.inbox.put(IncomingMessage(request_id, "new_request", payload))
    while True:
        message = scheduler.outbox.get(timeout=timeout_s)
        if message.type == "error":
            raise RuntimeError(
                f"Scheduler error for {message.request_id}: {message.data}"
            )
        elif message.request_id == request_id and message.type == "result":
            assert isinstance(message.data, StagePayload)
            return message.data
        else:
            pass


@dataclass(frozen=True, kw_only=True)
class ThinkerFrameObservation:
    reply_token_id: int | None
    yield_probability: float

    @classmethod
    def from_payload(cls, payload: StagePayload) -> ThinkerFrameObservation:
        assert isinstance(payload.data, dict)
        reply_token_id = payload.data["reply_token_id"]
        yield_probability = payload.data["yield_prob"]
        assert reply_token_id is None or isinstance(reply_token_id, int)
        assert isinstance(yield_probability, float)
        assert {
            "audio_proj_ms",
            "fusion_window_ms",
            "sglang_backbone_ms",
            "yield_head_ms",
            "thinker_step_ms",
        } <= payload.data["micro_timings"].keys()
        return cls(reply_token_id=reply_token_id, yield_probability=yield_probability)


def run_gpu_thinker_session(
    scheduler: OmniScheduler[AmphionLiveUnitRequestData],
    session_id: str,
    *,
    mode: SessionMode,
    insert_text: str,
    frames: torch.Tensor,
) -> list[ThinkerFrameObservation]:
    sid = SessionIdentity(session_id)
    open_op = SessionOperation(
        operation="open", session_identity=sid, stages=("thinker",)
    )
    open_req = OmniRequest(
        inputs=None,
        params={"mode": mode},
        metadata={SESSION_METADATA_KEY: open_op.to_dict()},
    )
    send_scheduler_request(
        scheduler,
        f"{session_id}-open",
        StagePayload(f"{session_id}-open", open_req, None),
    )

    ins_chunk = TimedChunk(
        "text",
        0.0,
        0.0,
        0,
        {"role": "user", "text": insert_text},
        format=AMPHIONLIVE_INSERT_FORMAT,
        eos=False,
    )
    ins_op = SessionOperation(
        operation="append", session_identity=sid, stages=("thinker",), chunk=ins_chunk
    )
    ins_req = OmniRequest(
        inputs=None,
        params={},
        metadata={SESSION_METADATA_KEY: ins_op.to_dict()},
    )
    send_scheduler_request(
        scheduler,
        f"{session_id}-ins",
        StagePayload(
            f"{session_id}-ins",
            ins_req,
            {
                "encoder_frame": None,
                "insert": {"role": "user", "text": insert_text},
                "frame_index": 0,
                "eos": False,
                "micro_timings": {},
            },
        ),
    )

    frame_outputs: list[ThinkerFrameObservation] = []
    for frame_index in range(int(frames.shape[0])):
        audio_chunk = TimedChunk(
            "audio",
            frame_index * 80.0,
            80.0,
            frame_index + 1,
            b"",
            format="pcm16",
            eos=False,
        )
        append_op = SessionOperation(
            operation="append",
            session_identity=sid,
            stages=("thinker",),
            chunk=audio_chunk,
        )
        append_req = OmniRequest(
            inputs=None,
            params={},
            metadata={SESSION_METADATA_KEY: append_op.to_dict()},
        )
        completed = send_scheduler_request(
            scheduler,
            f"{session_id}-f-{frame_index}",
            StagePayload(
                f"{session_id}-f-{frame_index}",
                append_req,
                {
                    "encoder_frame": frames[frame_index],
                    "block_rms": 0.001,
                    "speech_prob": 0.0,
                    "is_listening_speech": False,
                    "is_talking_over_speech": False,
                    "frame_index": frame_index,
                    "insert": None,
                    "eos": False,
                    "micro_timings": {},
                },
            ),
        )
        frame_outputs.append(ThinkerFrameObservation.from_payload(completed))

    close_op = SessionOperation(
        operation="close", session_identity=sid, stages=("thinker",)
    )
    close_req = OmniRequest(
        inputs=None,
        params={},
        metadata={SESSION_METADATA_KEY: close_op.to_dict()},
    )
    send_scheduler_request(
        scheduler,
        f"{session_id}-close",
        StagePayload(f"{session_id}-close", close_req, None),
    )
    return frame_outputs


def run_pytorch_reference_session(
    model_dir: str,
    *,
    is_hybrid: bool,
    insert_text: str,
    frames: torch.Tensor,
) -> tuple[list[int | None], list[float]]:
    spec = AmphionLiveSpec.from_model_dir(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    layout = SessionPromptLayout.from_spec(tokenizer, spec)
    if is_hybrid:
        causal_lm: Qwen3_5ForCausalLM | Qwen3ForCausalLM = (
            Qwen3_5ForCausalLM.from_pretrained(
                model_dir, dtype=torch.bfloat16, attn_implementation="sdpa"
            )
            .to("cuda")
            .eval()
        )
    else:
        causal_lm = (
            Qwen3ForCausalLM.from_pretrained(
                model_dir, dtype=torch.bfloat16, attn_implementation="sdpa"
            )
            .to("cuda")
            .eval()
        )
    heads = DuplexHeads.from_spec(spec, device="cuda")
    embed_layer = causal_lm.get_input_embeddings()
    history_len = spec.fusion_window_frames - 1

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        sys_ids = layout.system_token_ids(layout.system_text("qa"), tools=False)
        ins_ids = layout.message_token_ids("user", insert_text)
        fusion_history: torch.Tensor | None = None
        kv_cache: Cache | None = None

        def run_slots(
            text_embeds: torch.Tensor,
            user_embeds: torch.Tensor,
            closed_mask: torch.Tensor,
        ) -> torch.Tensor:
            nonlocal fusion_history, kv_cache
            fused, projected = heads.fusion(
                text_embeds, user_embeds, closed_mask, history=fusion_history
            )
            if fusion_history is None:
                fusion_history = projected[:, -history_len:]
            else:
                fusion_history = torch.cat([fusion_history, projected], dim=1)[
                    :, -history_len:
                ]
            output = causal_lm.model(
                inputs_embeds=fused.to(text_embeds.dtype),
                past_key_values=kv_cache,
                use_cache=True,
            )
            kv_cache = output.past_key_values
            return output.last_hidden_state[0, -1]

        sys_embeds = embed_layer(torch.tensor([sys_ids], device="cuda"))
        run_slots(
            sys_embeds,
            torch.zeros_like(sys_embeds),
            torch.zeros((1, len(sys_ids)), dtype=torch.bool, device="cuda"),
        )
        ins_embeds = embed_layer(torch.tensor([ins_ids], device="cuda"))
        run_slots(
            ins_embeds,
            torch.zeros_like(ins_embeds),
            torch.zeros((1, len(ins_ids)), dtype=torch.bool, device="cuda"),
        )

        prev_token_id = spec.pad_token_id
        is_open = False
        reply_ids: list[int] | None = None
        text_finished = False
        yield_history: torch.Tensor | None = None
        ref_tokens: list[int | None] = []
        ref_yield_probs: list[float] = []
        header_tail = layout.header_ids[1:]

        for frame_index in range(int(frames.shape[0])):
            token_in = prev_token_id
            if token_in == spec.im_start_token_id:
                is_open = True
            else:
                pass
            is_closed = (not is_open) or (token_in == spec.pad_token_id)
            if token_in == spec.im_end_token_id:
                is_open = False
            else:
                pass
            slot_text = embed_layer(torch.tensor([[token_in]], device="cuda"))
            slot_user = heads.project_user(frames[frame_index].to("cuda")[None]).to(
                slot_text.dtype
            )[None]
            hidden = run_slots(
                slot_text, slot_user, torch.tensor([[is_closed]], device="cuda")
            )
            logits = causal_lm.lm_head(hidden)
            token_id = int(logits.argmax().item())
            yield_out = heads.readout_yield_logits_batched(
                hidden.unsqueeze(0),
                frames[frame_index : frame_index + 1].to("cuda"),
                audio_histories=[yield_history],
                text_frames=[not is_closed],
                readouts=[spec.decode_preset.yield_readout],
                null_logit_penalties=[0.0],
            )
            yield_history = yield_out.audio_histories[0]
            ref_yield_probs.append(float(yield_out.selected_logits.sigmoid().item()))

            emitted_token: int | None = None
            if (
                reply_ids is not None
                and not text_finished
                and token_id not in (spec.pad_token_id, spec.tool_open_token_id)
            ):
                if token_id == spec.im_end_token_id:
                    text_finished = True
                    reply_ids = None
                else:
                    reply_ids.append(token_id)
                    emitted_token = token_id
            else:
                pass

            if token_id == spec.im_start_token_id:
                previous_header = spec.im_start_token_id
                for forced_token in header_tail:
                    header_embed = embed_layer(
                        torch.tensor([[previous_header]], device="cuda")
                    )
                    run_slots(
                        header_embed,
                        torch.zeros_like(header_embed),
                        torch.zeros((1, 1), dtype=torch.bool, device="cuda"),
                    )
                    previous_header = forced_token
                is_open = True
                last_header_embed = embed_layer(
                    torch.tensor([[previous_header]], device="cuda")
                )
                first_hidden = run_slots(
                    last_header_embed,
                    torch.zeros_like(last_header_embed),
                    torch.zeros((1, 1), dtype=torch.bool, device="cuda"),
                )
                first_logits = causal_lm.lm_head(first_hidden).clone()
                first_logits[spec.pad_token_id] = float("-inf")
                first_token = int(first_logits.argmax().item())
                reply_ids = []
                text_finished = False
                if first_token == spec.im_end_token_id:
                    text_finished = True
                    reply_ids = None
                else:
                    reply_ids.append(first_token)
                    emitted_token = first_token
                token_id = first_token
            else:
                pass
            ref_tokens.append(emitted_token)
            prev_token_id = token_id

    return ref_tokens, ref_yield_probs


@pytest.mark.accelerator
@pytest.mark.benchmark
@pytest.mark.serial
@pytest.mark.parametrize(
    ("env_var", "is_hybrid"),
    [
        ("AMPHIONLIVE_9B_MODEL_DIR", True),
        ("AMPHIONLIVE_4B_MODEL_DIR", False),
        ("AMPHIONLIVE_1_7B_MODEL_DIR", False),
    ],
)
def test_gpu_thinker_parity_and_session_isolation(
    env_var: str, is_hybrid: bool
) -> None:
    """Verify BF16 SGLang Thinker parity vs PyTorch, N=2 isolation, and micro-timings."""
    require_cuda()
    model_dir = os.environ.get(env_var)
    if not model_dir or not Path(model_dir).is_dir():
        pytest.skip(f"Set {env_var} to an exported AmphionLive model directory")
    else:
        pass

    torch.manual_seed(42)
    frames_a = torch.randn(32, 1024) * 0.05
    frames_b = torch.randn(32, 1024) * 0.08
    prompt_a = "Say hello in five short words."
    prompt_b = "Count from one to ten."

    scheduler = create_thinker_scheduler(
        model_dir,
        dtype="bfloat16",
        device="cuda",
        gpu_id=0,
        max_open_sessions=4,
        total_gpu_memory_fraction=0.55,
    )
    assert scheduler.session_bridge is not None
    assert not scheduler.session_bridge.sessions
    assert not scheduler.session_bridge.units_by_request_id
    assert not scheduler.tree_cache.session_records()
    assert scheduler.outbox.empty()
    sgl_runner = scheduler.model_runner.tp_worker.model_runner
    if is_hybrid:
        assert not isinstance(
            sgl_runner.prefill_cuda_graph_runner, PrefillCudaGraphRunner
        )
    else:
        assert isinstance(sgl_runner.prefill_cuda_graph_runner, PrefillCudaGraphRunner)
    scheduler.outbox = queue.Queue()
    loop_thread = threading.Thread(target=scheduler.start, daemon=True)
    loop_thread.start()
    try:
        solo_outputs_a = run_gpu_thinker_session(
            scheduler, "solo-a", mode="qa", insert_text=prompt_a, frames=frames_a
        )
        solo_outputs_b = run_gpu_thinker_session(
            scheduler, "solo-b", mode="qa", insert_text=prompt_b, frames=frames_b
        )
        # Concurrent N=2 interleaved run verifies hybrid Mamba + KV state isolation.
        sid_a = SessionIdentity("iso-a")
        sid_b = SessionIdentity("iso-b")
        for sid, prompt in ((sid_a, prompt_a), (sid_b, prompt_b)):
            open_op = SessionOperation(
                operation="open", session_identity=sid, stages=("thinker",)
            )
            send_scheduler_request(
                scheduler,
                f"{sid.id}-open",
                StagePayload(
                    f"{sid.id}-open",
                    OmniRequest(
                        None,
                        params={"mode": "qa"},
                        metadata={SESSION_METADATA_KEY: open_op.to_dict()},
                    ),
                    None,
                ),
            )
            ins_chunk = TimedChunk(
                "text",
                0.0,
                0.0,
                0,
                {"role": "user", "text": prompt},
                format=AMPHIONLIVE_INSERT_FORMAT,
                eos=False,
            )
            ins_op = SessionOperation(
                operation="append",
                session_identity=sid,
                stages=("thinker",),
                chunk=ins_chunk,
            )
            send_scheduler_request(
                scheduler,
                f"{sid.id}-ins",
                StagePayload(
                    f"{sid.id}-ins",
                    OmniRequest(
                        None,
                        params={},
                        metadata={SESSION_METADATA_KEY: ins_op.to_dict()},
                    ),
                    {
                        "encoder_frame": None,
                        "insert": {"role": "user", "text": prompt},
                        "frame_index": 0,
                        "eos": False,
                        "micro_timings": {},
                    },
                ),
            )
        interleaved_a: list[ThinkerFrameObservation] = []
        interleaved_b: list[ThinkerFrameObservation] = []
        for frame_index in range(int(frames_a.shape[0])):
            req_a = f"iso-a-f-{frame_index}"
            req_b = f"iso-b-f-{frame_index}"
            for sid, req_id, frame_tensor in (
                (sid_a, req_a, frames_a[frame_index]),
                (sid_b, req_b, frames_b[frame_index]),
            ):
                audio_chunk = TimedChunk(
                    "audio",
                    frame_index * 80.0,
                    80.0,
                    frame_index + 1,
                    b"",
                    format="pcm16",
                    eos=False,
                )
                append_op = SessionOperation(
                    operation="append",
                    session_identity=sid,
                    stages=("thinker",),
                    chunk=audio_chunk,
                )
                scheduler.inbox.put(
                    IncomingMessage(
                        req_id,
                        "new_request",
                        StagePayload(
                            req_id,
                            OmniRequest(
                                None,
                                params={},
                                metadata={SESSION_METADATA_KEY: append_op.to_dict()},
                            ),
                            {
                                "encoder_frame": frame_tensor,
                                "block_rms": 0.001,
                                "speech_prob": 0.0,
                                "is_listening_speech": False,
                                "is_talking_over_speech": False,
                                "frame_index": frame_index,
                                "insert": None,
                                "eos": False,
                                "micro_timings": {},
                            },
                        ),
                    )
                )
            received: dict[str, ThinkerFrameObservation] = {}
            while len(received) < 2:
                message = scheduler.outbox.get(timeout=90.0)
                if message.type == "error":
                    raise RuntimeError(f"Batch error: {message.data}")
                elif message.type == "result":
                    assert isinstance(message.data, StagePayload)
                    received[message.request_id] = ThinkerFrameObservation.from_payload(
                        message.data
                    )
                else:
                    pass
            interleaved_a.append(received[req_a])
            interleaved_b.append(received[req_b])
        for sid in (sid_a, sid_b):
            close_op = SessionOperation(
                operation="close", session_identity=sid, stages=("thinker",)
            )
            send_scheduler_request(
                scheduler,
                f"{sid.id}-close",
                StagePayload(
                    f"{sid.id}-close",
                    OmniRequest(
                        None,
                        params={},
                        metadata={SESSION_METADATA_KEY: close_op.to_dict()},
                    ),
                    None,
                ),
            )
    finally:
        scheduler.stop()
        loop_thread.join(timeout=15.0)
        del sgl_runner, scheduler
        torch.cuda.empty_cache()

    for solo_frames, interleaved_frames in (
        (solo_outputs_a, interleaved_a),
        (solo_outputs_b, interleaved_b),
    ):
        yield_differences: list[float] = []
        for solo_frame, interleaved_frame in zip(
            solo_frames, interleaved_frames, strict=True
        ):
            assert solo_frame.reply_token_id == interleaved_frame.reply_token_id
            yield_differences.append(
                abs(solo_frame.yield_probability - interleaved_frame.yield_probability)
            )
        assert statistics.fmean(yield_differences) <= 1e-3
        assert max(yield_differences) <= 1e-2

    solo_tokens = [frame.reply_token_id for frame in solo_outputs_a]
    solo_yields = [frame.yield_probability for frame in solo_outputs_a]
    ref_tokens, ref_yields = run_pytorch_reference_session(
        model_dir, is_hybrid=is_hybrid, insert_text=prompt_a, frames=frames_a
    )
    torch.cuda.empty_cache()
    agreement = sum(a == b for a, b in zip(solo_tokens, ref_tokens)) / len(ref_tokens)
    ref_yield_deltas = [abs(a - b) for a, b in zip(solo_yields, ref_yields)]
    # Measured BF16 prefill-CG vs PyTorch SDPA single-frame max delta on seeded inputs is 2.84e-3 (mean <= 1e-3).
    max_ref_yield_limit = 5e-3
    assert agreement >= 0.99
    assert statistics.fmean(ref_yield_deltas) <= 1e-3
    assert max(ref_yield_deltas) <= max_ref_yield_limit


@pytest.mark.parametrize(("device", "gpu_id"), [("cuda", 2), ("cpu", None)])
def test_create_thinker_scheduler_forwards_device_to_builder(
    monkeypatch: pytest.MonkeyPatch, device: str, gpu_id: int | None
) -> None:
    monkeypatch.setattr(
        "sglang_omni.platforms.current_platform", Mock(device_type="cuda")
    )
    load_spec = Mock(return_value=make_test_spec())
    build_scheduler = Mock(return_value=Mock(spec=OmniScheduler))
    monkeypatch.setattr(AmphionLiveSpec, "from_model_dir", load_spec)
    monkeypatch.setattr(AmphionLiveThinkerEngineBuilder, "build", build_scheduler)

    scheduler = create_thinker_scheduler(
        "unused", device=device, gpu_id=gpu_id, sliding_window_mode="off"
    )
    load_spec.assert_called_once_with("unused")
    assert scheduler is build_scheduler.return_value
    assert build_scheduler.call_args.kwargs["device"] == device
    assert build_scheduler.call_args.kwargs["gpu_id"] == gpu_id


@pytest.mark.parametrize(
    ("sliding_window_mode", "skip_server_warmup", "is_cut_warmed"),
    [("basic", False, True), ("off", False, False), ("basic", True, False)],
)
def test_post_scheduler_setup_warms_the_history_cut_kernel_with_the_sessions(
    monkeypatch: pytest.MonkeyPatch,
    sliding_window_mode: str,
    skip_server_warmup: bool,
    is_cut_warmed: bool,
) -> None:
    """A windowed thinker compiles its fused cut kernel during server warmup, once; an unwindowed thinker or a skipped warmup never does."""
    builder = AmphionLiveThinkerEngineBuilder(
        make_test_spec(),
        context_window=AmphionLiveContextWindowConfig(
            sliding_window_mode=sliding_window_mode
        ),
    )
    builder.adapter = Mock()
    builder.runner = Mock()
    warm_up_sessions = Mock()
    monkeypatch.setattr(builder, "warm_up_sessions", warm_up_sessions)
    scheduler = Mock()
    scheduler.server_args = ServerArgs(
        model_path="unused", skip_server_warmup=skip_server_warmup
    )

    builder.post_scheduler_setup(scheduler, Mock())

    assert warm_up_sessions.call_count == (0 if skip_server_warmup else 1)
    assert builder.runner.capture_header_fusion.call_count == (
        0 if skip_server_warmup else 1
    )
    assert scheduler.session_bridge.warmup_history_cut.call_count == int(is_cut_warmed)


def test_dense_qwen3_decode_reads_static_decode_embeds_buffer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dense Qwen3 decode capture with pending_decode_embeds=None must bind static buffer."""

    class StubDenseModel(AmphionLiveQwen3ForCausalLM):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self.embed: torch.nn.Embedding = torch.nn.Embedding(32, 16)
            self.pending_decode_embeds = None
            self.decode_embeds_buffer = None

        def get_input_embeddings(self) -> torch.nn.Embedding:
            return self.embed

    seen_ptrs: list[int] = []
    seen_values: list[torch.Tensor] = []

    def fake_super_forward(
        self: SGLangQwen3ForCausalLM,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        get_embedding: bool = False,
        pp_proxy_tensors: PPProxyTensors | None = None,
    ) -> torch.Tensor:
        assert input_embeds is not None
        seen_ptrs.append(input_embeds.data_ptr())
        seen_values.append(input_embeds.clone())
        return input_embeds

    monkeypatch.setattr(SGLangQwen3ForCausalLM, "forward", fake_super_forward)

    model = StubDenseModel()
    static_buf = model.ensure_decode_embeds_buffer(8)
    decode_batch = Mock(spec=ForwardBatch, forward_mode=ForwardMode.DECODE)
    input_ids = torch.tensor([1, 2], dtype=torch.long)
    positions = torch.tensor([5, 6], dtype=torch.long)

    # Capture step: pending_decode_embeds is None, must still read from static_buf.
    model.set_decode_input_embeds(None)
    model.forward(input_ids=input_ids, positions=positions, forward_batch=decode_batch)
    assert seen_ptrs[-1] == static_buf.data_ptr()

    # Burst decode replay step: fused residual embeds copied in-place into static_buf.
    fused_burst = torch.randn(2, 16)
    model.set_decode_input_embeds(fused_burst)
    model.forward(input_ids=input_ids, positions=positions, forward_batch=decode_batch)
    assert seen_ptrs[-1] == static_buf.data_ptr()
    assert torch.allclose(seen_values[-1], fused_burst)


@pytest.mark.accelerator
def test_dense_static_decode_embeds_buffer_cuda_graph_replay_matches_eager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Synthetic-weights CUDA graph test: replay preserves in-place fusion residuals."""
    require_cuda()

    device = torch.device("cuda")

    class StubDenseGraphModel(AmphionLiveQwen3ForCausalLM):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self.embed: torch.nn.Embedding = torch.nn.Embedding(
                32, 16, device=device, dtype=torch.bfloat16
            )
            self.head: torch.nn.Linear = torch.nn.Linear(
                16, 32, bias=False, device=device, dtype=torch.bfloat16
            )
            self.pending_decode_embeds = None
            self.decode_embeds_buffer = None

        def get_input_embeddings(self) -> torch.nn.Embedding:
            return self.embed

    def fake_super_forward(
        self: StubDenseGraphModel,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        get_embedding: bool = False,
        pp_proxy_tensors: PPProxyTensors | None = None,
    ) -> torch.Tensor:
        hidden = input_embeds if input_embeds is not None else self.embed(input_ids)
        return self.head(hidden)

    monkeypatch.setattr(SGLangQwen3ForCausalLM, "forward", fake_super_forward)

    model = StubDenseGraphModel().eval()
    model.ensure_decode_embeds_buffer(4)
    decode_batch = Mock(spec=ForwardBatch, forward_mode=ForwardMode.DECODE)
    input_ids = torch.tensor([3, 7], dtype=torch.long, device=device)
    positions = torch.tensor([10, 11], dtype=torch.long, device=device)
    output_buf = torch.empty((2, 32), dtype=torch.bfloat16, device=device)

    # Warmup and capture while pending_decode_embeds is None (matches SGLang capture).
    model.set_decode_input_embeds(None)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            out = model.forward(
                input_ids=input_ids, positions=positions, forward_batch=decode_batch
            )
            output_buf.copy_(out)
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = model.forward(
            input_ids=input_ids, positions=positions, forward_batch=decode_batch
        )
        output_buf.copy_(captured)

    # Replay with non-zero fusion residual embeddings copied into the static buffer.
    fused_burst = torch.randn((2, 16), device=device, dtype=torch.bfloat16)
    model.set_decode_input_embeds(fused_burst)
    graph.replay()
    torch.cuda.synchronize()

    expected = model.head(fused_burst)
    max_abs = float((output_buf.float() - expected.float()).abs().max().item())
    assert max_abs <= 1e-4


@dataclass(kw_only=True)
class WindowHarness:
    adapter: AmphionLiveThinkerAdapter
    model: MinimalBackboneDouble
    heads: DuplexHeads


def make_window_harness(
    window: AmphionLiveContextWindowConfig,
    *,
    spec: AmphionLiveSpec | None = None,
    rotary_embedding: SimpleNamespace | None = None,
) -> WindowHarness:
    resolved_spec = make_test_spec() if spec is None else spec
    tokenizer = WordChatTokenizer(bos_token_id=0)
    model = MinimalBackboneDouble(vocab_size=128, hidden_size=resolved_spec.hidden_size)
    heads = DuplexHeads(
        hidden_size=resolved_spec.hidden_size,
        encoder_dim=resolved_spec.encoder_dim,
        fusion_dim=resolved_spec.fusion_dim,
        fusion_window_frames=resolved_spec.fusion_window_frames,
        open_user_norm=resolved_spec.open_user_norm,
        yield_audio=resolved_spec.yield_audio,
    ).eval()
    adapter = AmphionLiveThinkerAdapter(
        model,
        heads,
        spec=resolved_spec,
        layout=make_test_layout(tokenizer),
        tokenizer=tokenizer,
        context_length=DEFAULT_CONTEXT_LENGTH,
        default_idle_pause=False,
        context_window=window,
        rotary_embedding=(
            neox_rotary_embedding(128, 128)
            if rotary_embedding is None and window.sliding_window_mode != "off"
            else rotary_embedding
        ),
    )
    return WindowHarness(adapter=adapter, model=model, heads=heads)


def neox_rotary_embedding(head_size: int, rotary_dim: int) -> SimpleNamespace:
    """The cos_sin_cache rows of a Neox RoPE over the first rotary_dim dims, laid out as SGLang's RotaryEmbedding keeps them."""
    # note (wangzihao): SGLang's RotaryEmbedding imports a vLLM kernel when no GPU is visible, so the tests build its cache rows.
    angles = torch.outer(
        torch.arange(4096, dtype=torch.float32),
        1.0
        / ROPE_THETA
        ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim),
    )
    return SimpleNamespace(
        head_size=head_size,
        rotary_dim=rotary_dim,
        is_neox_style=True,
        cos_sin_cache=torch.cat((angles.cos(), angles.sin()), dim=-1),
    )


def frame_chunk(frame_index: int) -> TimedChunk:
    return TimedChunk(
        "audio", frame_index * 80.0, 80.0, frame_index, b"", format="pcm16", eos=False
    )


def frame_payload(
    session_identity: SessionIdentity, frame_index: int, *, insert_words: int = 0
) -> StagePayload:
    return StagePayload(
        f"{session_identity.id}-{frame_index}",
        OmniRequest(inputs=None),
        {
            "encoder_frame": torch.full((16,), float(frame_index % 7) / 7.0),
            "block_rms": 0.001,
            "is_listening_speech": False,
            "is_talking_over_speech": False,
            "frame_index": frame_index,
            "insert": (
                {"role": "user", "text": " ".join(["word"] * insert_words)}
                if insert_words
                else None
            ),
            "eos": False,
            "micro_timings": {},
        },
    )


def build_frame_unit(
    harness: WindowHarness,
    session_identity: SessionIdentity,
    frame_index: int,
    *,
    insert_words: int = 0,
) -> AmphionLiveUnitRequestData:
    """Queue an optional insert and build one frame unit as the session bridge does."""
    chunk = frame_chunk(frame_index)
    payload = frame_payload(session_identity, frame_index, insert_words=insert_words)
    assert not harness.adapter.prepare_unit(
        session_identity, chunk, payload
    ).bypass_generation
    return harness.adapter.build(session_identity, chunk, payload)


def finish_frame_unit(
    harness: WindowHarness,
    session_identity: SessionIdentity,
    unit: AmphionLiveUnitRequestData,
) -> torch.Tensor:
    """Prefill the unit's fusion rows and finish it; returns the rows it added to the session."""
    materialize_prefill_fusion_batch(
        [unit],
        embed_layer=harness.model.get_input_embeddings(),
        heads=harness.heads,
        pad_token_id=harness.adapter.spec.pad_token_id,
        fusion_history_len=harness.adapter.fusion_history_len,
    )
    state = harness.adapter.states[session_identity]
    assert unit.prefill_plan is not None
    new_positions = unit.prefill_plan.expected_new_positions
    unit_rows = torch.cat(
        slice_fusion_suffix(state, state.position_count - new_positions, new_positions)
    )
    harness.adapter.result(session_identity, unit)
    return unit_rows


def bridge_history_length(state: AmphionLiveSessionState) -> int:
    """Tokens the streaming session puts ahead of the next unit: every KV position and the carried last sampled token."""
    return 0 if state.position_count == 0 else state.position_count + 1


@dataclass(kw_only=True)
class RetainedSessionKV:
    req_pool_idx: int
    cache_protected_len: int
    kv_committed_len: int
    kv_allocated_len: int
    holds_kv: bool = True

    def set_row_len(self, end: int) -> None:
        self.kv_committed_len = end
        self.kv_allocated_len = end


@pytest.mark.parametrize("variant", ["9b", "4b", "1_7b"])
def test_variant_window_reaches_the_thinker_and_sizes_a_pool_for_every_session(
    variant: str,
) -> None:
    """Each variant hands its window to the thinker, fits one session at its high watermark in the context, and sizes the KV pool for max_sessions of them; a partial window keeps the variant's own watermarks, which a dense variant used to lose to the 9B ones."""
    config = Variants[variant](
        model_path="unused", window={"sliding_window_mode": "basic"}
    )
    assert config.window == Variants[variant](model_path="unused").window
    thinker_kwargs = config.stage_factory_kwargs("thinker")
    window = AmphionLiveContextWindowConfig.model_validate(
        {
            field_name: thinker_kwargs[field_name]
            for field_name in AmphionLiveContextWindowConfig.model_fields
        }
    )
    assert window == config.window
    builder = AmphionLiveThinkerEngineBuilder(
        make_test_spec(), max_open_sessions=config.max_sessions, context_window=window
    )
    builder.layout = make_test_layout(MinimalChatTokenizer())
    session_peak_tokens = window.window_high_tokens + max_burst_tokens(
        len(builder.layout.header_ids), MAX_TOOL_TOKENS
    )

    assert session_peak_tokens <= DEFAULT_CONTEXT_LENGTH
    assert (
        builder.generation_defaults(dtype="bfloat16")["max_total_tokens"]
        >= config.max_sessions * session_peak_tokens
    )


@pytest.mark.parametrize("rotary_dims", [(64, 64), (64, 32)])
def test_windowed_builder_needs_every_rotary_module_to_share_one_rope_cache(
    monkeypatch: pytest.MonkeyPatch, rotary_dims: tuple[int, int]
) -> None:
    """A cut re-encodes every layer's keys with one cos_sin_cache, so a windowed builder refuses rotary modules that disagree instead of corrupting the other layers' keys."""
    monkeypatch.setattr(DuplexHeads, "from_spec", Mock())
    model = torch.nn.Module()
    model.config = SimpleNamespace(hidden_size=32)
    model.get_input_embeddings = lambda: torch.nn.Embedding(4, 32)
    model.layers = torch.nn.ModuleList()
    for rotary_dim in rotary_dims:
        rotary_embedding = RotaryEmbedding.__new__(RotaryEmbedding)
        torch.nn.Module.__init__(rotary_embedding)
        rotary_embedding.rotary_dim = rotary_dim
        rotary_embedding.is_neox_style = True
        rotary_embedding.cos_sin_cache = torch.zeros(16, rotary_dim)
        model.layers.append(rotary_embedding)
    builder = AmphionLiveThinkerEngineBuilder(make_test_spec())
    builder.tokenizer = WordChatTokenizer()
    builder.layout = make_test_layout(builder.tokenizer)

    if rotary_dims[0] == rotary_dims[1]:
        builder.make_adapters(model)
        assert builder.adapter.rotary_embedding is model.layers[0]
    else:
        with pytest.raises(ValueError, match="share one RoPE rotary_dim"):
            builder.make_adapters(model)


def test_window_watermarks_too_close_to_hold_a_cut_are_refused() -> None:
    with pytest.raises(ValidationError, match="window_low_tokens"):
        AmphionLiveContextWindowConfig(window_high_tokens=512, window_low_tokens=448)
    AmphionLiveContextWindowConfig(
        sliding_window_mode="off", window_high_tokens=512, window_low_tokens=448
    )


def make_attention_kv_cache(**options: str) -> MHATokenToKVPool:
    return MHATokenToKVPool(
        size=64,
        page_size=1,
        dtype=torch.bfloat16,
        head_num=2,
        head_dim=128,
        layer_num=2,
        device="cpu",
        enable_memory_saver=False,
        **options,
    )


def hybrid_pool_over(kv_cache: MHATokenToKVPool) -> HybridLinearKVPool:
    hybrid_pool = HybridLinearKVPool.__new__(HybridLinearKVPool)
    hybrid_pool.full_kv_pool = kv_cache
    return hybrid_pool


@pytest.mark.parametrize(
    ("kv_cache", "pool_tokens", "refusal"),
    [
        (make_attention_kv_cache(), 64, None),
        (hybrid_pool_over(make_attention_kv_cache()), 64, None),
        (make_attention_kv_cache(), 63, "fewer than the 64"),
        (make_attention_kv_cache(kv_cache_layout="hnd"), 64, "NHD layout"),
    ],
    ids=["dense", "hybrid_attention_pool", "pool_too_small", "hnd"],
)
def test_windowed_thinker_refuses_a_kv_cache_it_cannot_cut_or_fill(
    kv_cache: MHATokenToKVPool | HybridLinearKVPool,
    pool_tokens: int,
    refusal: str | None,
) -> None:
    """A hybrid pool is checked through its attention pool, and a pool short of every session's ceiling fails at startup instead of mid-call."""
    if refusal is None:
        check_context_window_kv_cache(
            attention_kv_cache(kv_cache),
            pool_tokens=pool_tokens,
            required_pool_tokens=64,
        )
    else:
        with pytest.raises(ValueError, match=refusal):
            check_context_window_kv_cache(
                attention_kv_cache(kv_cache),
                pool_tokens=pool_tokens,
                required_pool_tokens=64,
            )


class CutWaveScheduler:
    """Scheduler surface the cut-wave admission reads; a cutting unit lets its siblings reach the inbox mid-admission."""

    def __init__(
        self,
        sibling_request_ids: list[str],
        cut_request_id: str,
        *,
        tp_size: int,
        is_paused: bool,
    ) -> None:
        self.session_bridge = SimpleNamespace(history_cut_count=0)
        self.tp_size = tp_size
        self.pause_state = SimpleNamespace(paused=is_paused)
        self.inbox: list[str] = []
        self.sibling_request_ids = sibling_request_ids
        self.cut_request_id = cut_request_id
        self.admitted_request_ids: list[str] = []

    def recv_requests(self) -> list[str]:
        drained = self.inbox
        self.inbox = []
        return drained

    def take_deferred_request_payloads(self) -> list[str]:
        return []

    def process_input_requests(self, recv_reqs: list[str]) -> None:
        for request_id in recv_reqs:
            self.admitted_request_ids.append(request_id)
            if request_id == self.cut_request_id:
                self.session_bridge.history_cut_count += 1
                self.inbox.extend(self.sibling_request_ids)
            else:
                pass


@pytest.mark.parametrize(
    ("is_cut_wave", "tp_size", "is_paused", "is_redrained"),
    [
        (True, 1, False, True),
        (False, 1, False, False),
        (True, 2, False, False),
        (True, 1, True, False),
    ],
    ids=["cut", "no_cut", "multi_rank", "paused"],
)
def test_units_arriving_during_a_history_cut_join_the_same_admission_pass(
    is_cut_wave: bool, tp_size: int, is_paused: bool, is_redrained: bool
) -> None:
    """A cut used to strand the wave's later units for a second prefill batch; on one unpaused TP rank they now join the pass before the next batch forms."""
    siblings = [f"unit-{index}" for index in range(2, 16)]
    scheduler = CutWaveScheduler(
        siblings,
        "unit-1" if is_cut_wave else "no-cut",
        tp_size=tp_size,
        is_paused=is_paused,
    )
    if not is_cut_wave:
        scheduler.inbox.extend(siblings)
    else:
        pass

    OmniScheduler.process_input_and_cut_wave_requests(scheduler, ["unit-0", "unit-1"])

    if is_redrained:
        assert scheduler.admitted_request_ids == ["unit-0", "unit-1", *siblings]
        assert scheduler.inbox == []
    else:
        assert scheduler.admitted_request_ids == ["unit-0", "unit-1"]
        assert scheduler.inbox == siblings


def open_hybrid_session(
    harness: WindowHarness, session_identity: SessionIdentity
) -> AmphionLiveUnitRequestData:
    """Open a hybrid session and build its system_prefix opening unit as the session bridge does."""
    request = OmniRequest(inputs=None, params={"mode": "qa"})
    opening = harness.adapter.open(session_identity, request)
    assert opening is not None
    prefix = harness.adapter.build(
        session_identity, opening, StagePayload(session_identity.id, request, None)
    )
    assert prefix.phase == "system_prefix" and prefix.prefill_plan is None
    return prefix


@pytest.mark.parametrize("model_type", ["qwen3_5_text", "qwen3"])
def test_history_cuts_keep_the_pinned_system_prompt_and_newest_unit_aligned_with_the_session(
    model_type: ModelArchitectureType,
) -> None:
    """A hybrid opening prefills exactly the system prompt and a dense first frame splits it off; either way repeated cuts drop whole old units, keep the pinned rows and the newest unit, and leave the fusion rows on the session positions."""
    torch.manual_seed(11)
    harness = make_window_harness(
        AmphionLiveContextWindowConfig(window_high_tokens=256, window_low_tokens=128),
        spec=replace(make_test_spec(), model_type=model_type),
    )
    adapter = harness.adapter
    session_identity = SessionIdentity("pinned-prefix")
    if adapter.spec.is_hybrid_backbone:
        prefix = open_hybrid_session(harness, session_identity)
        assert (
            adapter.plan_history_cut(
                session_identity, prefix, 0, DEFAULT_CONTEXT_LENGTH
            )
            is None
        )
        assert adapter.result(session_identity, prefix).data == {"opened": True}
    else:
        adapter.open(session_identity, OmniRequest(inputs=None, params={"mode": "qa"}))
    state = adapter.states[session_identity]
    system_length = len(state.system_ids)

    frame_index = 0
    while state.history_cut_count < 2:
        assert frame_index < 64, "the window never cut"
        unit = build_frame_unit(harness, session_identity, frame_index, insert_words=20)
        newest_unit_rows = (
            state.completed_unit_fusion_rows[-1]
            if state.completed_unit_fusion_rows
            else None
        )
        cut = adapter.plan_history_cut(
            session_identity, unit, bridge_history_length(state), DEFAULT_CONTEXT_LENGTH
        )
        if cut is not None:
            assert cut.ranges[0][0] == state.unit_starts[0] == system_length
            adapter.on_history_cut(session_identity, cut)
            assert state.completed_unit_fusion_rows[-1] is newest_unit_rows
        else:
            pass
        finish_frame_unit(harness, session_identity, unit)
        pinned_rows = state.pinned_fusion_rows
        assert pinned_rows is not None and int(pinned_rows.shape[0]) == system_length
        unit_lengths = [int(rows.shape[0]) for rows in state.completed_unit_fusion_rows]
        assert state.unit_starts == [
            system_length + sum(unit_lengths[:unit_index])
            for unit_index in range(len(unit_lengths))
        ]
        assert state.position_count == system_length + sum(unit_lengths)
        assert torch.equal(
            torch.cat(slice_fusion_suffix(state, 0, state.position_count)),
            torch.cat([pinned_rows, *state.completed_unit_fusion_rows]),
        )
        frame_index += 1


@pytest.mark.parametrize("min_user_speech_frames", [3, MAX_VAD_HISTORY_BLOCKS + 44])
def test_frames_completed_without_generation_keep_a_bounded_voice_history_covering_a_speech_run(
    min_user_speech_frames: int,
) -> None:
    """Idle-paused and audio-only frames record voice activity in a bounded history; a min_user_speech_frames past the default bound used to be trimmed below one whole run, so a long user turn never counted."""
    adapter = make_session_adapter()
    session_identity = SessionIdentity("bypass-vad-bound")
    adapter.open(session_identity, OmniRequest(None, params={"system_ids": [1]}))
    state = adapter.states[session_identity]
    state.decode_preset = replace(
        state.decode_preset, min_user_speech_frames=min_user_speech_frames
    )
    state.is_idle_paused = True
    chunk = TimedChunk("audio", 0, 80, 0, b"pcm")
    block_count = 4 * MAX_VAD_HISTORY_BLOCKS + 1
    for block_index in range(block_count):
        adapter.complete_without_generation(
            session_identity,
            chunk,
            StagePayload(
                str(block_index),
                OmniRequest(None),
                {
                    "encoder_frame": (
                        torch.zeros(adapter.spec.encoder_dim)
                        if block_index % 4
                        else None
                    ),
                    "is_listening_speech": True,
                    "is_talking_over_speech": True,
                },
            ),
        )
        assert state.user_speech_run(block_index, 0, min_user_speech_frames) == min(
            block_index + 1, min_user_speech_frames
        )

    assert len(state.block_listening) < 2 * max(
        MAX_VAD_HISTORY_BLOCKS, min_user_speech_frames + 17
    )
    assert state.block_history_base_index + len(state.block_listening) == block_count
    assert not state.is_speech_at(0)


def test_consecutive_large_inserts_are_refused_before_the_window_overflows() -> None:
    """A second 2000-token insert after a 2048-token system prompt and first insert left the newest unit alone past the high watermark, where no cut could reach; the insert, the unit and the cut plan now refuse it before any state changes."""
    harness = make_window_harness(
        AmphionLiveContextWindowConfig(window_high_tokens=4096, window_low_tokens=2560)
    )
    adapter = harness.adapter
    session_identity = SessionIdentity("large-inserts")
    adapter.open(
        session_identity,
        OmniRequest(inputs=None, params={"mode": "qa", "system_ids": [1] * 2048}),
    )
    state = adapter.states[session_identity]
    envelope_tokens = len(adapter.layout.message_token_ids("user", "word")) - 1
    insert_words = 2000 - envelope_tokens
    finish_frame_unit(
        harness,
        session_identity,
        build_frame_unit(harness, session_identity, 0, insert_words=insert_words),
    )
    assert state.position_count == 2048 + 2000 + 1
    positions_before = state.position_count
    blocks_before = list(state.block_listening)
    unit_starts_before = list(state.unit_starts)

    with pytest.raises(ValueError, match="limit for one frame"):
        build_frame_unit(harness, session_identity, 1, insert_words=insert_words)
    assert state.pending_inserts == []

    queued_insert = adapter.layout.message_token_ids(
        "user", " ".join(["word"] * insert_words)
    )
    state.pending_inserts = [queued_insert]
    with pytest.raises(ContextExhaustedError, match="high watermark"):
        build_frame_unit(harness, session_identity, 1)
    assert state.pending_inserts == [queued_insert]
    assert state.unit_rollback is None
    state.pending_inserts = []

    unit = build_frame_unit(harness, session_identity, 1)
    with pytest.raises(ContextExhaustedError, match="history capacity"):
        adapter.plan_history_cut(
            session_identity, unit, bridge_history_length(state), 1024
        )
    assert state.unit_starts == unit_starts_before
    assert state.position_count == positions_before
    assert state.block_listening[:-1] == blocks_before


def native_session_with_history(session_id: str, history_length: int) -> Session:
    """A streaming SGLang session that finished one request over history_length prompt tokens."""
    native_session = Session(0, session_id, streaming=True)
    history_ids = array("q", [1] * history_length)
    history_request = native_session.create_req(
        TokenizedGenerateReqInput(
            rid=f"{session_id}-history",
            input_text=None,
            input_ids=history_ids,
            input_embeds=None,
            mm_inputs=None,
            token_type_ids=None,
            sampling_params=SamplingParams(max_new_tokens=1),
            return_logprob=False,
            logprob_start_len=-1,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
            session_params=SessionParams(id=session_id),
        ),
        None,
        1000,
    )
    history_request.output_ids = [2]
    history_request.full_untruncated_fill_ids = history_ids
    native_session.finish_req(history_request)
    return native_session


def test_hybrid_session_that_lost_its_kv_after_a_cut_fails_alone_at_admission() -> None:
    """A hybrid session that lost its KV after a cut used to fail inside the prefill batch, which aborted every healthy session sharing it; it now fails at its own admission while a sibling admits normally."""
    harness = make_window_harness(
        AmphionLiveContextWindowConfig(window_high_tokens=256, window_low_tokens=128),
        spec=replace(make_test_spec(), model_type="qwen3_5_text"),
    )
    adapter = harness.adapter
    lost, healthy = SessionIdentity("lost"), SessionIdentity("healthy")
    native_sessions: dict[str, Session] = {}
    records: dict[str, RetainedSessionKV] = {}
    for session_identity in (lost, healthy):
        adapter.result(session_identity, open_hybrid_session(harness, session_identity))
        for frame_index in range(2):
            finish_frame_unit(
                harness,
                session_identity,
                build_frame_unit(harness, session_identity, frame_index),
            )
        position_count = adapter.states[session_identity].position_count
        native_sessions[session_identity.id] = native_session_with_history(
            session_identity.id, position_count
        )
        records[session_identity.id] = RetainedSessionKV(
            req_pool_idx=0,
            cache_protected_len=0,
            kv_committed_len=position_count,
            kv_allocated_len=position_count,
            holds_kv=session_identity == healthy,
        )
    adapter.states[lost].history_cut_count = 1
    scheduler = Mock(spec=OmniScheduler)
    scheduler.max_req_len = DEFAULT_CONTEXT_LENGTH
    scheduler.model_config = SimpleNamespace(vocab_size=128)
    scheduler.tree_cache = SimpleNamespace(session_records=lambda: records)
    scheduler.session_controller = SimpleNamespace(get=native_sessions.get)
    scheduler.deferred_request_payloads = {}
    scheduler.active_session_unit = MethodType(
        OmniScheduler.active_session_unit, scheduler
    )
    bridge = ARSessionBridge(scheduler, adapter)
    scheduler.session_bridge = bridge
    unit_data: dict[SessionIdentity, AmphionLiveUnitRequestData] = {}
    for session_identity in (lost, healthy):
        bridge.sessions[session_identity.id] = BridgeSession(
            session_identity=session_identity
        )
        bridge.accept(
            frame_payload(session_identity, 2),
            SessionOperation("append", session_identity, ("thinker",), frame_chunk(2)),
        )
        unit_data[session_identity] = build_frame_unit(harness, session_identity, 2)
    lost_state = adapter.states[lost]
    lost_positions_before = lost_state.position_count
    lost_history_before = native_sessions[lost.id].committed_origin_len

    lost_payload = unit_data[lost].stage_payload
    assert lost_payload is not None
    OmniScheduler.enqueue_built_request(scheduler, lost_payload, False, unit_data[lost])
    healthy_payload = unit_data[healthy].stage_payload
    assert healthy_payload is not None
    bridge.create_session_request(healthy_payload, unit_data[healthy])

    request_id, error = scheduler.emit_request_error.call_args.args
    assert request_id == lost_payload.request_id
    assert isinstance(error, ContextExhaustedError)
    assert "lost KV state after a history cut" in str(error)
    scheduler.emit_request_error.assert_called_once()
    assert lost_state.position_count == lost_positions_before
    assert lost_state.unit_rollback is None
    assert native_sessions[lost.id].committed_origin_len == lost_history_before
    assert list(bridge.units_by_request_id) == [healthy_payload.request_id]
    assert bridge.sessions[lost.id].unit is None
    healthy_unit = bridge.units_by_request_id[healthy_payload.request_id]
    assert healthy_unit.session_request is not None
    assert unit_data[healthy].session_history_length == bridge_history_length(
        adapter.states[healthy]
    )


def abort_session_unit(
    adapter: AmphionLiveThinkerAdapter, session_identity: SessionIdentity
) -> None:
    adapter.on_abort(
        session_identity,
        SessionUnit(
            request_id="aborted",
            session_identity=session_identity,
            stages=(),
            chunk=frame_chunk(0),
        ),
    )


@pytest.mark.parametrize("is_after_cut", [False, True])
def test_aborted_unit_retries_like_it_never_ran_and_keeps_a_committed_cut(
    is_after_cut: bool,
) -> None:
    """An abort after prefill fusion left the frame in the barge-in replay history, and an abort after the unit's cut must keep the cut whose KV is gone; the retried unit now leaves the session as if the abort never happened."""
    window = AmphionLiveContextWindowConfig(
        sliding_window_mode="basic" if is_after_cut else "off",
        window_high_tokens=256,
        window_low_tokens=128,
    )
    torch.manual_seed(3)
    reference = make_window_harness(window)
    torch.manual_seed(3)
    aborted = make_window_harness(window)
    pair = (reference, aborted)
    session_identity = SessionIdentity("rollback")
    for harness in pair:
        harness.adapter.open(
            session_identity, OmniRequest(inputs=None, params={"mode": "qa"})
        )
    for frame_index in range(64):
        units = [
            build_frame_unit(harness, session_identity, frame_index, insert_words=30)
            for harness in pair
        ]
        cuts = [
            harness.adapter.plan_history_cut(
                session_identity,
                unit,
                bridge_history_length(harness.adapter.states[session_identity]),
                DEFAULT_CONTEXT_LENGTH,
            )
            for harness, unit in zip(pair, units)
        ]
        assert cuts[0] == cuts[1]
        if cuts[0] is not None or (frame_index == 3 and not is_after_cut):
            break
        else:
            for harness, unit in zip(pair, units):
                finish_frame_unit(harness, session_identity, unit)
    [cut, _] = cuts
    state = aborted.adapter.states[session_identity]
    positions_before = state.position_count
    for harness, unit in zip(pair, units):
        if cut is not None:
            harness.adapter.on_history_cut(session_identity, cut)
        else:
            pass
        materialize_prefill_fusion_batch(
            [unit],
            embed_layer=harness.model.get_input_embeddings(),
            heads=harness.heads,
            pad_token_id=harness.adapter.spec.pad_token_id,
            fusion_history_len=harness.adapter.fusion_history_len,
        )

    abort_session_unit(aborted.adapter, session_identity)
    retried_unit = build_frame_unit(aborted, session_identity, frame_index)

    assert (cut is not None) == is_after_cut
    assert state.position_count == positions_before - (0 if cut is None else cut.length)
    assert state.history_cut_count == int(is_after_cut)
    assert (
        aborted.adapter.plan_history_cut(
            session_identity,
            retried_unit,
            bridge_history_length(state),
            DEFAULT_CONTEXT_LENGTH,
        )
        is None
    )
    finish_frame_unit(aborted, session_identity, retried_unit)
    reference.adapter.result(session_identity, units[0])
    expected = reference.adapter.states[session_identity]
    assert state.position_count == expected.position_count
    assert state.unit_starts == expected.unit_starts
    assert state.block_listening == expected.block_listening
    assert [(frame, closed) for frame, _, closed in state.recent_users] == [
        (frame, closed) for frame, _, closed in expected.recent_users
    ]
    assert all(
        torch.equal(user, expected_user)
        for (_, user, _), (_, expected_user, _) in zip(
            state.recent_users, expected.recent_users
        )
    )
    assert torch.equal(state.fusion_history, expected.fusion_history)
    assert torch.equal(
        torch.cat(slice_fusion_suffix(state, 0, state.position_count)),
        torch.cat(slice_fusion_suffix(expected, 0, expected.position_count)),
    )


def test_unit_aborted_mid_reply_header_restores_the_reply_and_header_state() -> None:
    """An abort while a reply header decoded left the header open and the reply grown, so the retried frame continued tokens the session never kept."""
    harness = make_window_harness(WINDOW_OFF)
    session_identity = SessionIdentity("rollback-mid-header")
    harness.adapter.open(
        session_identity, OmniRequest(inputs=None, params={"mode": "qa"})
    )
    state = harness.adapter.states[session_identity]
    finish_frame_unit(
        harness, session_identity, build_frame_unit(harness, session_identity, 0)
    )
    state.active_reply = ActiveReplyState(reply_id=1, start_frame=0, token_ids=[30])
    state.recent_yield_probs = [0.1]
    build_frame_unit(harness, session_identity, 1)
    header_state = (
        state.in_header,
        state.is_open,
        state.yield_pending,
        state.prev_token_id,
        state.reply_counter,
        list(state.recent_yield_probs),
    )
    assert state.active_reply is not None
    state.active_reply.token_ids.append(31)
    state.in_header = state.is_open = state.yield_pending = True
    state.prev_token_id = harness.adapter.spec.im_start_token_id
    state.reply_counter += 1
    state.recent_yield_probs.append(0.9)
    state.yielded_reply_ids.append(1)

    abort_session_unit(harness.adapter, session_identity)

    assert state.active_reply == ActiveReplyState(
        reply_id=1, start_frame=0, token_ids=[30]
    )
    assert header_state == (
        state.in_header,
        state.is_open,
        state.yield_pending,
        state.prev_token_id,
        state.reply_counter,
        state.recent_yield_probs,
    )
    assert list(state.yielded_reply_ids) == []


def test_a_failed_hybrid_opening_closes_the_session_once_and_reopens_clean() -> None:
    """A failed hybrid opening unit closes its session exactly once and drops its state, so a fresh open of the same session id starts clean."""
    adapter = make_window_harness(
        WINDOW_OFF, spec=replace(make_test_spec(), model_type="qwen3_5_text")
    ).adapter
    scheduler = Mock(spec=OmniScheduler)
    scheduler.max_running_requests = 4
    scheduler.session_controller = Mock()
    scheduler.session_controller.open.return_value = SimpleNamespace(success=True)
    scheduler.session_controller.get.return_value = None
    scheduler.tree_cache = SimpleNamespace(session_records=lambda: {})
    scheduler.deferred_request_payloads = {}
    scheduler.active_session_unit = MethodType(
        OmniScheduler.active_session_unit, scheduler
    )
    bridge = ARSessionBridge(scheduler, adapter)
    scheduler.session_bridge = bridge
    error = ValueError("prefill rejected")
    bridge.create_session_request = Mock(side_effect=error)
    session_identity = SessionIdentity("opening-failure")
    request = OmniRequest(inputs=None, params={"mode": "qa"})
    opening = StagePayload(session_identity.id, request, None)
    operation = SessionOperation("open", session_identity, ("thinker",))
    assert bridge.apply_operation(opening, operation) == []
    opening_chunk = bridge.units_by_request_id[session_identity.id].chunk
    opening_data = adapter.build(session_identity, opening_chunk, opening)

    OmniScheduler.enqueue_built_request(scheduler, opening, False, opening_data)

    scheduler.emit_request_error.assert_called_once_with(opening.request_id, error)
    assert not bridge.units_by_request_id and not bridge.sessions
    assert session_identity not in adapter.states
    scheduler.session_controller.close.assert_called_once()
    reopened_identity = replace(session_identity, open_index=2)
    reopen_operation = SessionOperation("open", reopened_identity, ("thinker",))
    assert (
        bridge.apply_operation(StagePayload("reopen", request, None), reopen_operation)
        == []
    )
    assert adapter.states[reopened_identity].position_count == 0
    assert list(bridge.units_by_request_id) == ["reopen"]


@pytest.mark.parametrize(
    ("model_type", "high_tokens"), [("qwen3", 4096), ("qwen3_5_text", 12288)]
)
def test_builders_and_the_factory_default_to_their_backbone_watermarks(
    monkeypatch: pytest.MonkeyPatch, model_type: ModelArchitectureType, high_tokens: int
) -> None:
    """A dense builder without a window and a factory without watermarks used to take the 9B 12288-token high watermark; each now takes its backbone's own, and builders share no window."""
    spec = replace(make_test_spec(), model_type=model_type)
    builder = AmphionLiveThinkerEngineBuilder(spec)
    assert builder.context_window.window_high_tokens == high_tokens
    assert (
        builder.context_window
        is not AmphionLiveThinkerEngineBuilder(spec).context_window
    )
    monkeypatch.setattr(AmphionLiveSpec, "from_model_dir", Mock(return_value=spec))
    build = create_autospec(AmphionLiveThinkerEngineBuilder.build, return_value=Mock())
    monkeypatch.setattr(AmphionLiveThinkerEngineBuilder, "build", build)

    create_thinker_scheduler("unused", window_low_tokens=1024)

    built_window = build.call_args.args[0].context_window
    assert (built_window.window_high_tokens, built_window.window_low_tokens) == (
        high_tokens,
        1024,
    )


def test_fusion_suffix_matches_the_full_history_tail_for_every_split() -> None:
    """The suffix fed to prefill is exactly the tail of the pinned, completed and in-flight rows for every cached and uncached split."""
    full_history = torch.randn(15, 4, generator=torch.Generator().manual_seed(0))
    pinned_rows, *unit_rows = torch.split(full_history, [3, 5, 1, 2, 2, 1, 1])
    state = AmphionLiveSessionState(
        mode="qa",
        decode_preset=make_test_spec().decode_preset,
        system_ids=[1, 2, 3],
        prev_token_id=0,
        position_count=15,
        pinned_fusion_rows=pinned_rows,
        completed_unit_fusion_rows=unit_rows[:3],
        in_flight_fusion_rows=unit_rows[3:],
    )

    for cached_positions in range(state.position_count):
        uncached_positions = state.position_count - cached_positions
        assert torch.equal(
            torch.cat(slice_fusion_suffix(state, cached_positions, uncached_positions)),
            full_history[cached_positions:],
        )
    with pytest.raises(RuntimeError, match="not aligned"):
        slice_fusion_suffix(state, 0, state.position_count + 1)


def start_header_continuation(
    harness: WindowHarness, session_identity: SessionIdentity, frame_index: int
) -> AmphionLiveUnitRequestData:
    """Prefill one frame unit and answer it early, as a reply header that keeps decoding in the same unit does."""
    unit = build_frame_unit(harness, session_identity, frame_index)
    materialize_prefill_fusion_batch(
        [unit],
        embed_layer=harness.model.get_input_embeddings(),
        heads=harness.heads,
        pad_token_id=harness.adapter.spec.pad_token_id,
        fusion_history_len=harness.adapter.fusion_history_len,
    )
    unit.phase = "header_burst"
    unit.header_step_index = 0
    assert harness.adapter.early_result(session_identity, unit) is not None
    return unit


def decode_header_rows(state: AmphionLiveSessionState, row_count: int) -> None:
    for _ in range(row_count):
        state.in_flight_fusion_rows.append(torch.randn(1, 32))
        state.position_count += 1


def test_an_early_answered_unit_commits_its_header_continuation_as_one_cuttable_unit() -> (
    None
):
    """An early result used to commit the frame rows while the header kept decoding, splitting one session unit in two and dropping its rollback; the frame and its header rows now commit together at the continuation's end, and later cuts drop whole units."""
    torch.manual_seed(7)
    harness = make_window_harness(
        AmphionLiveContextWindowConfig(window_high_tokens=256, window_low_tokens=128)
    )
    adapter = harness.adapter
    session_identity = SessionIdentity("continuation-cut")
    adapter.open(session_identity, OmniRequest(inputs=None, params={"mode": "qa"}))
    state = adapter.states[session_identity]
    system_length = len(state.system_ids)
    finish_frame_unit(
        harness, session_identity, build_frame_unit(harness, session_identity, 0)
    )
    committed_units = len(state.unit_starts)
    unit = start_header_continuation(harness, session_identity, 1)
    frame_rows = sum(int(rows.shape[0]) for rows in state.in_flight_fusion_rows)
    assert len(state.unit_starts) == committed_units
    assert state.unit_rollback is not None
    decode_header_rows(state, 4)

    adapter.finish_continuation(unit)

    assert state.unit_rollback is None and not state.in_flight_fusion_rows
    assert len(state.unit_starts) == committed_units + 1
    assert int(state.completed_unit_fusion_rows[-1].shape[0]) == frame_rows + 4
    assert state.unit_starts[-1] + frame_rows + 4 == state.position_count
    frame_index = 2
    while state.history_cut_count == 0:
        assert frame_index < 64, "the window never cut"
        next_unit = build_frame_unit(
            harness, session_identity, frame_index, insert_words=30
        )
        cut = adapter.plan_history_cut(
            session_identity,
            next_unit,
            bridge_history_length(state),
            DEFAULT_CONTEXT_LENGTH,
        )
        if cut is not None:
            adapter.on_history_cut(session_identity, cut)
        else:
            pass
        finish_frame_unit(harness, session_identity, next_unit)
        frame_index += 1
    unit_lengths = [int(rows.shape[0]) for rows in state.completed_unit_fusion_rows]
    assert state.position_count == system_length + sum(unit_lengths)
    assert state.unit_starts == [
        system_length + sum(unit_lengths[:unit_index])
        for unit_index in range(len(unit_lengths))
    ]
    assert (
        int(torch.cat(slice_fusion_suffix(state, 0, state.position_count)).shape[0])
        == state.position_count
    )


def test_aborts_around_a_header_continuation_roll_back_the_unit_and_keep_one_opening() -> (
    None
):
    """An abort mid-continuation used to find the rollback already cleared by the early result, leaving the frame's rows counted; it now hands back the whole unit, and an aborted next unit keeps the deferred opening only until a payload carried it."""
    harness = make_window_harness(WINDOW_OFF)
    adapter = harness.adapter
    session_identity = SessionIdentity("continuation-abort")
    adapter.open(session_identity, OmniRequest(inputs=None, params={"mode": "qa"}))
    state = adapter.states[session_identity]
    finish_frame_unit(
        harness, session_identity, build_frame_unit(harness, session_identity, 0)
    )
    positions_before = state.position_count
    unit_starts_before = list(state.unit_starts)
    start_header_continuation(harness, session_identity, 1)
    decode_header_rows(state, 2)

    abort_session_unit(adapter, session_identity)

    assert state.position_count == positions_before
    assert state.unit_starts == unit_starts_before
    assert not state.in_flight_fusion_rows and state.unit_rollback is None
    adapter.finish_continuation(start_header_continuation(harness, session_identity, 1))
    opening = state.deferred_opening
    assert opening is not None
    materialize_prefill_fusion_batch(
        [build_frame_unit(harness, session_identity, 2)],
        embed_layer=harness.model.get_input_embeddings(),
        heads=harness.heads,
        pad_token_id=adapter.spec.pad_token_id,
        fusion_history_len=adapter.fusion_history_len,
    )
    abort_session_unit(adapter, session_identity)
    assert state.deferred_opening is opening
    start_header_continuation(harness, session_identity, 2)
    assert state.deferred_opening is None
    abort_session_unit(adapter, session_identity)
    assert state.deferred_opening is None
