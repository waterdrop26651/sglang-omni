# SPDX-License-Identifier: Apache-2.0
"""Turn one NexTick decision into a native session request and its outputs back into a stage payload."""

from __future__ import annotations

from array import array
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace

import torch
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.sampling.sampling_params import SamplingParams
from transformers import PreTrainedTokenizerBase

from sglang_omni.models.nextick.bundle import NexTickBundle
from sglang_omni.models.nextick.decision import (
    TimedTextInput,
    WindowRule,
    choose_window_seconds,
    deliver_timed_inputs,
    is_input_deliverable,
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
    prompt_ids: list[int] | None = None
    pending_inputs: list[TimedTextInput] = field(default_factory=list)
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
        delay_budget_seconds: float | None = None,
    ) -> None:
        self.bundle: NexTickBundle = bundle
        self.vocab_size: int = vocab_size
        # Default system prompt for streamed sessions without a per-session prompt.
        self.prompt_ids: list[int] | None = prompt_ids
        self.tokenizer: PreTrainedTokenizerBase | None = tokenizer
        self.fixed_window_seconds: float | None = fixed_window_seconds
        self.window_rule: WindowRule = (
            replace(bundle.windows, delay_budget_seconds=delay_budget_seconds)
            if delay_budget_seconds is not None and bundle.windows.window_seconds
            else bundle.windows
        )
        self.states: dict[SessionIdentity, NexTickSessionState] = {}

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        state = NexTickSessionState()
        inputs = request.inputs if isinstance(request.inputs, dict) else {}
        raw_prompt_ids = inputs.get("prompt_ids")
        if raw_prompt_ids is not None:
            if (
                not isinstance(raw_prompt_ids, Sequence)
                or isinstance(raw_prompt_ids, (str, bytes, bytearray))
                or any(type(token) is not int for token in raw_prompt_ids)
            ):
                raise ValueError("prompt_ids must be a sequence of integers")
            else:
                state.prompt_ids = [int(token) for token in raw_prompt_ids]
        elif inputs.get("instructions"):
            if self.tokenizer is None:
                raise ValueError("NexTick session instructions require a tokenizer")
            else:
                prompt = self.tokenizer.apply_chat_template(
                    [{"role": "system", "content": str(inputs["instructions"])}],
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                state.prompt_ids = list(
                    prompt["input_ids"] if isinstance(prompt, Mapping) else prompt
                )
        else:
            pass

        for index, item in enumerate(inputs.get("timed_inputs") or ()):
            if not isinstance(item, Mapping):
                raise ValueError("Each timed input must be a mapping")
            else:
                after_call_seconds = item.get("after_call_at")
                state.pending_inputs.append(
                    TimedTextInput(
                        at_seconds=float(item["at"]),
                        text=str(item["text"]),
                        kind_order=int(item.get("kind_order", 0)),
                        position=int(item.get("position", index)),
                        after_call_seconds=(
                            None
                            if after_call_seconds is None
                            else float(after_call_seconds)
                        ),
                    )
                )
        self.states[session_identity] = state

    def close(self, session_identity: SessionIdentity) -> None:
        self.states.pop(session_identity)

    def fixed_interval_seconds(self) -> float | None:
        """An explicit interval takes precedence over a bundle's native schedule."""
        if self.fixed_window_seconds is not None:
            return self.fixed_window_seconds
        elif not self.window_rule.window_seconds:
            return self.window_rule.floor_seconds
        else:
            return None

    def prepare_unit(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        payload: StagePayload,
    ) -> ARSessionPreparation:
        """Queue frames until the window ends. Speech and timed inputs can wake adaptive windows."""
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
            arrivals = [
                item.at_seconds
                for item in state.pending_inputs
                if is_input_deliverable(item, state.window_start_seconds)
            ]
            window_seconds = (
                self.window_rule.floor_seconds
                if state.window_seconds is None
                or any(arrival <= state.window_start_seconds for arrival in arrivals)
                else state.window_seconds
            )
            end_seconds, _ = window_end_seconds(
                state.window_start_seconds,
                window_seconds,
                self.window_rule.floor_seconds,
                float("inf"),
                [*state.onset_seconds, *arrivals],
            )
        if payload.data["is_last"] or unit_end_seconds >= end_seconds - 1e-9:
            return ARSessionPreparation()
        else:
            # An unfinished window must not look like a decision to stop speaking.
            payload.data = {"is_decision": False}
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
            session_prompt_ids = (
                state.prompt_ids if state.prompt_ids is not None else self.prompt_ids
            )
            assert (
                session_prompt_ids is not None
            ), "streamed sessions need a system prompt"
            prompt_ids = list(session_prompt_ids) if state.is_prompt_pending else []
            if state.pending_inputs:
                ready_texts, state.pending_inputs = deliver_timed_inputs(
                    state.pending_inputs,
                    state.window_start_seconds,
                    payload.data["unit_end_seconds"],
                )
            else:
                ready_texts = []
            if ready_texts:
                assert self.tokenizer is not None, "timed inputs require a tokenizer"
                text_ids: list[int] = list(
                    self.tokenizer.encode(
                        "\n".join(ready_texts), add_special_tokens=False
                    )
                )
            else:
                text_ids = []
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
            else choose_window_seconds(window_probabilities, self.window_rule)
        )
        request_data.decision_record = {
            "is_decision": True,
            "end_of_turn": self.bundle.token_ids.turn_eos in token_ids,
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
