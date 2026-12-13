# SPDX-License-Identifier: Apache-2.0
"""Turn one NexTick decision into a native session request and its outputs back into a stage payload."""

from __future__ import annotations

from array import array
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field

import torch
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.sampling.sampling_params import SamplingParams
from transformers import PreTrainedTokenizerBase

from sglang_omni.models.nextick.bundle import NexTickBundle
from sglang_omni.models.nextick.decision import (
    choose_window_seconds,
    window_end_seconds,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.scheduling.sglang_backend.ar_session import (
    ARSessionAdapter,
    ARSessionPreparation,
)
from sglang_omni.scheduling.sglang_backend.request_data import (
    EmbeddingSpan,
    SGLangARRequestData,
)

DECISION_FORMAT = "nextick.decision"


@dataclass
class NexTickSessionState:
    is_prompt_pending: bool = True
    # First-step P(<|chunk_eos|>) of the silent decisions since the model last spoke, oldest first.
    silent_run_probabilities: list[float] = field(default_factory=list)
    # Streamed audio units: the open window, the frames heard in it and the user speech onsets that may cut it short.
    window_start_seconds: float = 0.0
    # The first adaptive window uses the floor until a decision chooses the next window.
    window_seconds: float | None = None
    queued_frames: list[torch.Tensor] = field(default_factory=list)
    speech_frame_count: int = 0
    speech_run_frames: int = 0
    onset_seconds: list[float] = field(default_factory=list)


@dataclass(frozen=True, kw_only=True)
class NexTickStep:
    eos_probability: float
    # The model's raw <|chunk_eos|> logit in its compute dtype; parity checks count its difference in bf16 ulps.
    eos_logit: float
    text_token_id: int
    # What the decoding rule picked; token_id differs from it only under teacher forcing.
    model_token_id: int
    token_id: int
    window_logits: list[float]


@dataclass
class NexTickDecisionRequestData(SGLangARRequestData):
    session_state: NexTickSessionState = field(default_factory=NexTickSessionState)
    # Teacher forcing: the tokens this decision emits, whatever the logits say; <|chunk_eos|> follows them.
    forced_token_ids: list[int] | None = None
    steps: list[NexTickStep] = field(default_factory=list)
    text_token_count: int = 0
    # Tokens of the open tool call, None outside one.
    tool_call_length: int | None = None
    is_cap_reached: bool = False
    decision_record: dict[str, object] | None = None


class NexTickThinkerAdapter(ARSessionAdapter):
    """One request per decision: the system prompt on the first, then the decision's frames and text input.

    A payload is either one whole decision (frames, text_ids, prompt_ids on the first) or one streamed audio unit
    (frames, speech_flags, unit_end_seconds, is_last); units are queued without generation until their window ends.
    """

    def __init__(
        self,
        bundle: NexTickBundle,
        vocab_size: int,
        prompt_ids: list[int] | None = None,
        tokenizer: PreTrainedTokenizerBase | None = None,
        fixed_window_seconds: float | None = None,
    ) -> None:
        self.bundle: NexTickBundle = bundle
        self.vocab_size: int = vocab_size
        # The system prompt streamed sessions open with; whole-decision payloads carry their own.
        self.prompt_ids: list[int] | None = prompt_ids
        # Decodes a decision's text for streamed sessions; replay checks read token ids only.
        self.tokenizer: PreTrainedTokenizerBase | None = tokenizer
        self.fixed_window_seconds: float | None = fixed_window_seconds
        self.states: dict[SessionIdentity, NexTickSessionState] = {}

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        self.states[session_identity] = NexTickSessionState()

    def close(self, session_identity: SessionIdentity) -> None:
        self.states.pop(session_identity)

    def fixed_interval_seconds(self) -> float | None:
        """An explicit interval takes precedence over a bundle's native schedule."""
        if self.fixed_window_seconds is not None:
            return self.fixed_window_seconds
        elif not self.bundle.windows.window_seconds:
            return self.bundle.windows.floor_seconds
        else:
            return None

    def prepare_unit(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        payload: StagePayload,
    ) -> ARSessionPreparation:
        """Queue frames until the window ends. Speech can wake only an adaptive window."""
        if "unit_end_seconds" not in payload.data:
            return ARSessionPreparation()
        else:
            pass
        state = self.states[session_identity]
        unit_end_seconds: float = payload.data["unit_end_seconds"]
        state.queued_frames.append(payload.data["frames"])
        fixed_seconds = self.fixed_interval_seconds()
        if fixed_seconds is not None:
            end_seconds = state.window_start_seconds + fixed_seconds
        else:
            speech_flags: list[bool] = payload.data["speech_flags"]
            onset_rule = self.bundle.speech_onsets
            for is_speech in speech_flags:
                state.speech_frame_count += 1
                state.speech_run_frames = (
                    state.speech_run_frames + 1 if is_speech else 0
                )
                if state.speech_run_frames == onset_rule.speech_frames:
                    # The replay's own arithmetic: an onset at a window's start can round just past it and cut that window.
                    state.onset_seconds.append(
                        state.speech_frame_count * onset_rule.frame_seconds
                    )
                else:
                    pass
            windows = self.bundle.windows
            window_seconds = (
                windows.floor_seconds
                if state.window_seconds is None
                else state.window_seconds
            )
            end_seconds, _ = window_end_seconds(
                state.window_start_seconds,
                window_seconds,
                windows.floor_seconds,
                float("inf"),
                state.onset_seconds,
            )
        if payload.data["is_last"] or unit_end_seconds >= end_seconds - 1e-9:
            return ARSessionPreparation()
        else:
            # The frames wait in the queue; the unit's result carries nothing.
            payload.data = {}
            return ARSessionPreparation(bypass_generation=True)

    def build(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        payload: StagePayload,
    ) -> NexTickDecisionRequestData:
        state = self.states[session_identity]
        if "unit_end_seconds" in payload.data:
            frames = torch.cat(state.queued_frames)
            text_ids: list[int] = []
            assert (
                self.prompt_ids is not None
            ), "streamed sessions need the adapter's system prompt"
            prompt_ids = list(self.prompt_ids) if state.is_prompt_pending else []
            state.queued_frames.clear()
            state.window_start_seconds = payload.data["unit_end_seconds"]
            # An onset counts for a window it falls strictly inside, so one at this boundary may still cut the next.
            state.onset_seconds = [
                onset
                for onset in state.onset_seconds
                if onset > state.window_start_seconds
            ]
        else:
            frames = payload.data["frames"]
            text_ids = payload.data["text_ids"]
            prompt_ids = (
                list(payload.data["prompt_ids"]) if state.is_prompt_pending else []
            )
        state.is_prompt_pending = False
        # Span rows replace these placeholder ids; the previous decision's <|chunk_eos|> is the session's last output and comes first.
        token_ids = [
            *prompt_ids,
            *[self.bundle.token_ids.pad] * frames.shape[0],
            *text_ids,
        ]
        spans = (
            [
                EmbeddingSpan(
                    start=len(prompt_ids),
                    end=len(prompt_ids) + frames.shape[0],
                    input_embeds=frames,
                )
            ]
            if frames.shape[0]
            else []
        )
        decoding = self.bundle.decoding
        max_new_tokens = decoding.max_text_tokens + decoding.max_tool_call_tokens + 2
        sampling_params = SamplingParams(
            temperature=0,
            top_k=1,
            max_new_tokens=max_new_tokens,
            stop_token_ids={self.bundle.token_ids.chunk_eos},
            no_stop_trim=True,
            skip_special_tokens=False,
        )
        sampling_params.normalize(None)
        request = Req(
            payload.request_id,
            "",
            array("q", token_ids),
            sampling_params,
            vocab_size=self.vocab_size,
        )
        # No tokenizer: its eos is <|turn_eos|>, which NexTick emits as text and must not end a decision.
        request.tokenizer = None
        return NexTickDecisionRequestData(
            req=request,
            input_ids=torch.tensor(token_ids),
            max_new_tokens=max_new_tokens,
            stage_payload=payload,
            unit_embedding_spans=spans,
            session_state=state,
            forced_token_ids=payload.data.get("forced_token_ids"),
        )

    def close_decision(
        self, request_data: NexTickDecisionRequestData
    ) -> dict[str, object]:
        """The decision's record; the first call also updates the session's silent run and next window."""
        if request_data.decision_record is not None:
            return request_data.decision_record
        else:
            pass
        chunk_eos = self.bundle.token_ids.chunk_eos
        token_ids = [
            token_id for token_id in request_data.output_ids if token_id != chunk_eos
        ]
        state = request_data.session_state
        first_step_probability = request_data.steps[0].eos_probability
        if token_ids:
            state.silent_run_probabilities.clear()
        else:
            state.silent_run_probabilities.append(first_step_probability)
        last_window_logits = request_data.steps[-1].window_logits
        window_probabilities = (
            torch.tensor(last_window_logits).softmax(-1).tolist()
            if last_window_logits
            else []
        )
        fixed_seconds = self.fixed_interval_seconds()
        state.window_seconds = (
            fixed_seconds
            if fixed_seconds is not None
            else choose_window_seconds(window_probabilities, self.bundle.windows)
        )
        request_data.decision_record = {
            "token_ids": token_ids,
            "is_capped": request_data.is_cap_reached,
            "window_probabilities": window_probabilities,
            "text": "" if self.tokenizer is None else self.tokenizer.decode(token_ids),
            "window_seconds": state.window_seconds,
            "decision_end_seconds": state.window_start_seconds,
            "steps": [asdict(step) for step in request_data.steps],
        }
        return request_data.decision_record

    def flush(
        self,
        session_identity: SessionIdentity,
        request_data: NexTickDecisionRequestData,
    ) -> Iterable[TimedChunk]:
        """A streamed session's output: one record per decision, the last one ending the stream."""
        record = self.close_decision(request_data)
        return [
            TimedChunk(
                modality="text",
                t_start_ms=1000 * record["decision_end_seconds"],
                duration_ms=0,
                seq=0,
                payload=record,
                format=DECISION_FORMAT,
                eos=request_data.stage_payload.data["is_last"],
            )
        ]

    def result(
        self,
        session_identity: SessionIdentity,
        request_data: NexTickDecisionRequestData,
    ) -> StagePayload:
        payload = request_data.stage_payload
        return StagePayload(
            payload.request_id, payload.request, self.close_decision(request_data)
        )
