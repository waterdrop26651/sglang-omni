# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch

from sglang_omni.models.nextick.bundle import NexTickBundle, NexTickTokenIds
from sglang_omni.models.nextick.decision import DecodingRule, SpeechOnsetRule, WindowRule
from sglang_omni.models.nextick.model_runner import NexTickThinkerModelRunner
from sglang_omni.models.nextick.session_adapter import (
    NexTickDecisionRequestData,
    NexTickSessionState,
)

CHUNK_EOS, TOOL_START, TOOL_END = 100, 101, 102
WINDOW_LOGITS = [0.0] * 6
EOS_LOGIT = 20.0


def make_runner(
    max_text_tokens: int = 3, max_tool_call_tokens: int = 4
) -> NexTickThinkerModelRunner:
    runner = NexTickThinkerModelRunner.__new__(NexTickThinkerModelRunner)
    runner.bundle = NexTickBundle(
        llm_dir=Path("."),
        token_ids=NexTickTokenIds(
            chunk_eos=CHUNK_EOS,
            turn_eos=103,
            pad=104,
            tool_call_start=TOOL_START,
            tool_call_end=TOOL_END,
            window=(110, 111, 112, 113, 114, 115),
        ),
        decoding=DecodingRule(
            chunk_eos_threshold=0.5,
            silent_run_decisions=1,
            max_text_tokens=max_text_tokens,
            max_tool_call_tokens=max_tool_call_tokens,
        ),
        windows=WindowRule(
            window_seconds=(0.16, 0.32, 0.64, 1.28, 2.56, 5.12),
            floor_seconds=0.16,
            delay_budget_seconds=0.1,
        ),
        speech_onsets=SpeechOnsetRule(
            frame_seconds=0.08, speech_dbfs=-40.0, speech_frames=2
        ),
        prompt_ids={},
        allowed_tokens=torch.ones(120, dtype=torch.bool),
    )
    return runner


def test_first_step_uses_the_previous_silent_decision() -> None:
    runner = make_runner()
    alone = NexTickDecisionRequestData()
    assert runner.choose_token(alone, 0.6, EOS_LOGIT, 7, WINDOW_LOGITS) == CHUNK_EOS
    after_silence = NexTickDecisionRequestData(
        session_state=NexTickSessionState(silent_run_probabilities=[0.7])
    )
    # 0.6 * 0.7 < 0.5: the pair votes to speak.
    assert runner.choose_token(after_silence, 0.6, EOS_LOGIT, 7, WINDOW_LOGITS) == 7


def test_text_cap_closes_the_decision_one_step_later() -> None:
    runner = make_runner(max_text_tokens=3)
    data = NexTickDecisionRequestData()
    picked = [
        runner.choose_token(data, 0.1, EOS_LOGIT, token, WINDOW_LOGITS)
        for token in (1, 2, 3, 4)
    ]
    assert picked == [1, 2, 3, CHUNK_EOS]
    assert data.is_cap_reached and len(data.steps) == 4


def test_tool_call_tokens_do_not_count_toward_the_text_cap() -> None:
    runner = make_runner(max_text_tokens=2, max_tool_call_tokens=10)
    data = NexTickDecisionRequestData()
    picked = [
        runner.choose_token(data, 0.1, EOS_LOGIT, token, WINDOW_LOGITS)
        for token in (1, TOOL_START, 5, 6, TOOL_END, 2, 9)
    ]
    assert picked == [1, TOOL_START, 5, 6, TOOL_END, 2, CHUNK_EOS]
    assert data.text_token_count == 2 and data.tool_call_length is None


def test_teacher_forcing_records_the_rule_pick() -> None:
    runner = make_runner()
    data = NexTickDecisionRequestData(forced_token_ids=[5])
    assert runner.choose_token(data, 0.9, EOS_LOGIT, 7, WINDOW_LOGITS) == 5
    assert runner.choose_token(data, 0.1, EOS_LOGIT, 8, WINDOW_LOGITS) == CHUNK_EOS
    assert [step.model_token_id for step in data.steps] == [CHUNK_EOS, 8]


def test_a_chunked_prompt_records_no_step() -> None:
    runner = make_runner()
    runner.allowed_tokens = runner.bundle.allowed_tokens
    runner.window_token_ids = torch.tensor(runner.bundle.token_ids.window)
    chunked, whole = object(), object()
    requests = [
        SimpleNamespace(data=NexTickDecisionRequestData(req=chunked)),
        SimpleNamespace(data=NexTickDecisionRequestData(req=whole)),
    ]
    logits = torch.zeros(2, 120)
    logits[:, 7] = 5.0
    token_ids = runner.sample_next_token_ids(
        SimpleNamespace(next_token_logits=logits),
        None,
        SimpleNamespace(chunked_req=chunked),
        requests,
    )
    # The chunked row's token is discarded by the scheduler; only the whole prompt takes a step.
    assert token_ids.tolist() == [CHUNK_EOS, 7]
    assert [len(request.data.steps) for request in requests] == [0, 1]
