# SPDX-License-Identifier: Apache-2.0
"""NexTick thinker runner: audio frames as prefill rows and NexTick's own decoding rule."""

from __future__ import annotations

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.model_runner.prefill_inputs import (
    OmniPrefillInputs,
    attach_omni_prefill_inputs,
)
from sglang_omni.models.nextick.bundle import NexTickBundle
from sglang_omni.models.nextick.decision import stays_silent
from sglang_omni.models.nextick.session_adapter import (
    NexTickDecisionRequestData,
    NexTickStep,
)
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.sglang_backend.request_data import session_prefill_rows
from sglang_omni.scheduling.types import SchedulerRequest


class NexTickThinkerModelRunner(ModelRunner):
    """Greedy decoding with NexTick's <|chunk_eos|> threshold, speaking rule and per-decision token cap."""

    def __init__(
        self,
        tp_worker: ModelWorker,
        output_processor: SGLangOutputProcessor,
        bundle: NexTickBundle,
    ) -> None:
        super().__init__(tp_worker, output_processor)
        self.bundle: NexTickBundle = bundle
        self.embed_tokens: torch.nn.Module = self.model.get_input_embeddings()
        self.allowed_tokens: torch.Tensor = bundle.allowed_tokens.to(self.device)
        self.window_token_ids: torch.Tensor = torch.tensor(
            bundle.token_ids.window, dtype=torch.long, device=self.device
        )

    def custom_prefill_forward(
        self,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> GenerationBatchResult | None:
        rows = [
            session_prefill_rows(
                request.data,
                self.embed_tokens,
                forward_batch.input_ids.device,
                prefix_len=prefix_len,
                extend_len=extend_len,
            )
            for request, prefix_len, extend_len in zip(
                requests,
                forward_batch.extend_prefix_lens_cpu,
                forward_batch.extend_seq_lens_cpu,
                strict=True,
            )
        ]
        attach_omni_prefill_inputs(
            forward_batch, OmniPrefillInputs(input_embeds=torch.cat(rows, dim=0))
        )
        return None

    def sample_before_post_prefill(
        self,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> bool:
        return True

    def sample_before_post_decode(
        self,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> bool:
        return True

    def lookahead_eligible(self, batch: ScheduleBatch) -> bool:
        # Each step's choice depends on the decision's own counters, which lookahead would read a step early.
        return False

    def sample_next_token_ids(
        self,
        logits_output: LogitsProcessorOutput,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> torch.Tensor:
        chunk_eos = self.bundle.token_ids.chunk_eos
        logits = logits_output.next_token_logits.float()
        assert logits.shape[-1] == self.allowed_tokens.shape[0], logits.shape
        if self.window_token_ids.numel() == 0:
            window_logits: list[list[float]] = [[] for _ in requests]
        else:
            window_logits = logits[:, self.window_token_ids].tolist()
        eos_logits = logits[:, chunk_eos].tolist()
        allowed_logits = logits.masked_fill(~self.allowed_tokens, float("-inf"))
        eos_probabilities = allowed_logits.softmax(-1)[:, chunk_eos].tolist()
        allowed_logits[:, chunk_eos] = float("-inf")
        text_token_ids = allowed_logits.argmax(-1).tolist()
        # A prompt chunk before the last one samples a token the request discards; it must not count as a step.
        chunked_request = schedule_batch.chunked_req
        token_ids = [
            (
                chunk_eos
                if chunked_request is not None and request.data.req is chunked_request
                else self.choose_token(
                    request.data, eos_probability, eos_logit, text_token_id, row_window
                )
            )
            for request, eos_probability, eos_logit, text_token_id, row_window in zip(
                requests,
                eos_probabilities,
                eos_logits,
                text_token_ids,
                window_logits,
                strict=True,
            )
        ]
        return torch.tensor(token_ids, dtype=torch.long, device=logits.device)

    def choose_token(
        self,
        data: NexTickDecisionRequestData,
        eos_probability: float,
        eos_logit: float,
        text_token_id: int,
        window_logits: list[float],
    ) -> int:
        token_ids, rule = self.bundle.token_ids, self.bundle.decoding
        step = len(data.steps)
        if data.is_cap_reached:
            # The step after the cap only reads the window; the decision closes whatever the logits say.
            model_token_id = token_ids.chunk_eos
        elif step == 0:
            is_silent = stays_silent(
                eos_probability, data.session_state.silent_run_probabilities, rule
            )
            model_token_id = token_ids.chunk_eos if is_silent else text_token_id
        else:
            is_silent = eos_probability > rule.chunk_eos_threshold
            model_token_id = token_ids.chunk_eos if is_silent else text_token_id
        if data.forced_token_ids is None:
            token_id = model_token_id
        elif step < len(data.forced_token_ids):
            token_id = data.forced_token_ids[step]
        else:
            token_id = token_ids.chunk_eos
        data.steps.append(
            NexTickStep(
                eos_probability=eos_probability,
                eos_logit=eos_logit,
                text_token_id=text_token_id,
                model_token_id=model_token_id,
                token_id=token_id,
                window_logits=window_logits,
            )
        )
        if token_id == token_ids.chunk_eos:
            return token_id
        else:
            pass
        if token_id == token_ids.tool_call_start:
            data.tool_call_length = 0
        else:
            pass
        if data.tool_call_length is not None:
            data.tool_call_length += 1
            data.tool_call_length = (
                None if token_id == token_ids.tool_call_end else data.tool_call_length
            )
        else:
            data.text_token_count += 1
        data.is_cap_reached = (
            data.tool_call_length >= rule.max_tool_call_tokens
            if data.tool_call_length is not None
            else data.text_token_count >= rule.max_text_tokens
        )
        return token_id
