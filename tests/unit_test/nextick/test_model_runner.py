# SPDX-License-Identifier: Apache-2.0
"""Exercise Thinker sampling, session scheduling and warmup cleanup."""

from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from safetensors.torch import save_file
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.schedule_batch import ReqKvInfo, ScheduleBatch
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_context
from sglang.srt.session.session_controller import SessionController
from sglang.srt.session.streaming_session import SessionSlot
from sglang.test.tree_slots import tree_slots_of
from transformers import PreTrainedTokenizerBase

from sglang_omni.models.nextick.bundle import NexTickBundle, NexTickTokenIds
from sglang_omni.models.nextick.config import NexTickPipelineConfig
from sglang_omni.models.nextick.decision import (
    DecodingRule,
    SpeechOnsetRule,
    TimedTextInput,
    WindowRule,
)
from sglang_omni.models.nextick.model_runner import NexTickThinkerModelRunner
from sglang_omni.models.nextick.realtime import make_adapter
from sglang_omni.models.nextick.session_adapter import (
    NexTickDecisionRequestData,
    NexTickSessionState,
    NexTickThinkerAdapter,
)
from sglang_omni.models.nextick.thinker_stage import NexTickThinkerScheduler
from sglang_omni.platforms import current_platform
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, SessionLimits, TimedChunk
from sglang_omni.scheduling.message import OutgoingMessage
from sglang_omni.scheduling.sglang_backend.ar_session import ARSessionBridge
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.types import SchedulerRequest
from tests.unit_test.fixtures.pipeline_fakes import DenseModelConfig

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


def write_fixed_bundle(bundle_dir: Path, base_milliseconds: int) -> None:
    metadata = {
        "window_ms": [],
        "window_readout_position": None,
        "token_ids": {
            "chunk_eos": CHUNK_EOS,
            "turn_eos": 103,
            "pad": 104,
            "tool_call_start": TOOL_START,
            "tool_call_end": TOOL_END,
            "window": [],
        },
        "decoding": {
            "merge_eos_write": True,
            "chunk_eos_threshold": 0.5,
            "speak_window_decisions": 2,
            "max_tokens_per_chunk": 3,
            "max_tool_call_tokens": 4,
        },
        "schedule": {"base_ms": base_milliseconds},
        "prompt_ids": {"aqa": [1, 2]},
    }
    (bundle_dir / "nextick.json").write_text(json.dumps(metadata))
    allowed_tokens = torch.zeros(120, dtype=torch.bool)
    allowed_tokens[[7, 8, CHUNK_EOS, 103]] = True
    save_file(
        {"allowed_tokens": allowed_tokens}, bundle_dir / "allowed_tokens.safetensors"
    )


@pytest.mark.parametrize(
    ("base_milliseconds", "interval_seconds"), [(160, 0.16), (640, 0.64)]
)
def test_load_fixed_interval_bundle(
    tmp_path: Path, base_milliseconds: int, interval_seconds: float
) -> None:
    write_fixed_bundle(tmp_path, base_milliseconds)
    bundle = NexTickBundle.load(tmp_path)
    assert bundle.token_ids.window == ()
    assert bundle.windows == WindowRule(
        window_seconds=(), floor_seconds=interval_seconds, delay_budget_seconds=0.0
    )
    assert bundle.speech_onsets == SpeechOnsetRule(
        frame_seconds=0.08, speech_dbfs=-40.0, speech_frames=2
    )


def test_reject_window_tokens_without_intervals(tmp_path: Path) -> None:
    write_fixed_bundle(tmp_path, 640)
    path = tmp_path / "nextick.json"
    metadata = json.loads(path.read_text())
    metadata["token_ids"]["window"] = [110]
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="window token"):
        NexTickBundle.load(tmp_path)


@pytest.mark.parametrize("base_milliseconds", [0, -160])
def test_reject_nonpositive_fixed_interval(
    tmp_path: Path, base_milliseconds: int
) -> None:
    write_fixed_bundle(tmp_path, base_milliseconds)
    with pytest.raises(ValueError, match="base_ms"):
        NexTickBundle.load(tmp_path)


def test_sampling_without_window_tokens(tmp_path: Path) -> None:
    write_fixed_bundle(tmp_path, 160)
    bundle = NexTickBundle.load(tmp_path)
    with patch.object(current_platform, "get_device", return_value=torch.device("cpu")):
        runner = NexTickThinkerModelRunner(
            Mock(gpu_id=0), SGLangOutputProcessor(), bundle
        )
    assert runner.window_token_ids.dtype == torch.long
    assert runner.window_token_ids.numel() == 0
    decisions = [NexTickDecisionRequestData(), NexTickDecisionRequestData()]
    requests = [
        SchedulerRequest(request_id=str(index), data=decision)
        for index, decision in enumerate(decisions)
    ]
    logits = torch.zeros(2, 120)
    logits[:, 9] = 100.0
    logits[0, CHUNK_EOS] = 2.0
    # EOS has the highest allowed logit on both rows, but only the first clears the threshold.
    logits[1, CHUNK_EOS] = 0.2
    logits[1, 7] = 0.1
    tokens = runner.sample_next_token_ids(
        LogitsProcessorOutput(next_token_logits=logits),
        None,
        ScheduleBatch(reqs=[]),
        requests,
    )
    assert tokens.tolist() == [CHUNK_EOS, 7]
    assert [decision.steps[0].window_logits for decision in decisions] == [[], []]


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


def stream_unit(
    adapter: NexTickThinkerAdapter,
    identity: SessionIdentity,
    sequence: int,
) -> NexTickDecisionRequestData | None:
    chunk = TimedChunk("audio", sequence * 160, 160, sequence, b"", format="pcm16")
    payload = StagePayload(
        request_id=f"{identity.id}-{sequence}",
        request=OmniRequest(None),
        data={
            "frames": torch.full((2, 8), float(sequence)),
            "unit_end_seconds": (sequence + 1) * 0.16,
            "speech_flags": [False, False],
            "is_last": False,
        },
    )
    if adapter.prepare_unit(identity, chunk, payload).bypass_generation:
        return None
    else:
        with get_context().override_server_args(page_size=1):
            return adapter.build(identity, chunk, payload)


@pytest.mark.parametrize("template_result", [[3, 4], {"input_ids": [3, 4]}])
def test_realtime_instructions_and_prompt_ids_are_session_local(
    template_result: list[int] | dict[str, list[int]],
) -> None:
    realtime = make_adapter(Mock(), SessionLimits())
    request = realtime.request_builder({"instructions": "Answer briefly."})
    assert request.inputs == {"instructions": "Answer briefly."}
    assert realtime.request_builder({"instructions": ""}).inputs is None
    tokenizer = Mock(spec=PreTrainedTokenizerBase)
    tokenizer.apply_chat_template.return_value = template_result
    adapter = NexTickThinkerAdapter(
        make_runner().bundle, vocab_size=120, prompt_ids=[1, 2], tokenizer=tokenizer
    )
    instructed = SessionIdentity("instructions")
    explicit = SessionIdentity("explicit")
    empty = SessionIdentity("empty")
    default = SessionIdentity("default")
    adapter.open(instructed, request)
    adapter.open(
        explicit, OmniRequest({"prompt_ids": (5, 6), "instructions": "Ignored"})
    )
    adapter.open(empty, OmniRequest({"prompt_ids": []}))
    adapter.open(default, realtime.request_builder({}))
    tokenizer.apply_chat_template.assert_called_once_with(
        [{"role": "system", "content": "Answer briefly."}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    for identity, prompt in (
        (explicit, [5, 6]),
        (empty, []),
        (default, [1, 2]),
        (instructed, [3, 4]),
    ):
        first = stream_unit(adapter, identity, 0)
        second = stream_unit(adapter, identity, 1)
        assert first is not None and second is not None
        assert first.input_ids.tolist() == [*prompt, 104, 104]
        assert second.input_ids.tolist() == [104, 104]
        adapter.close(identity)


def test_open_rejects_invalid_inputs_before_storing_state() -> None:
    adapter = NexTickThinkerAdapter(make_runner().bundle, vocab_size=120)
    identity = SessionIdentity("invalid")
    for invalid in ("12", [1, "2"], [True]):
        with pytest.raises(ValueError, match="prompt_ids"):
            adapter.open(identity, OmniRequest({"prompt_ids": invalid}))
    with pytest.raises(ValueError, match="tokenizer"):
        adapter.open(identity, OmniRequest({"instructions": "Hello"}))
    with pytest.raises(ValueError, match="mapping"):
        adapter.open(identity, OmniRequest({"timed_inputs": ["missing time"]}))
    assert identity not in adapter.states


@pytest.mark.parametrize("tool_arrival_seconds", [0.2, 0.48])
def test_timed_text_wakes_at_the_next_grid_boundary_and_follows_audio(
    tool_arrival_seconds: float,
) -> None:
    runner = make_runner()
    tokenizer = Mock(spec=PreTrainedTokenizerBase)
    tokenizer.encode.side_effect = [[21, 22], [23]]
    tokenizer.decode.return_value = ""
    adapter = NexTickThinkerAdapter(
        runner.bundle, vocab_size=120, prompt_ids=[1, 2], tokenizer=tokenizer
    )
    identity = SessionIdentity("timed")
    adapter.open(
        identity,
        OmniRequest(
            {
                "timed_inputs": [
                    {"at": 0.34, "text": "second", "kind_order": 1, "position": 5},
                    {"at": 0.4, "text": "first"},
                    {"at": tool_arrival_seconds, "text": "tool", "after_call_at": 0.16},
                ]
            }
        ),
    )
    state = adapter.states[identity]
    assert state.pending_inputs == [
        TimedTextInput(at_seconds=0.34, text="second", kind_order=1, position=5),
        TimedTextInput(at_seconds=0.4, text="first", position=1),
        TimedTextInput(
            at_seconds=tool_arrival_seconds,
            text="tool",
            position=2,
            after_call_seconds=0.16,
        ),
    ]
    first = stream_unit(adapter, identity, 0)
    assert first is not None
    window_logits = [0.0, 0.0, 0.0, 20.0, 0.0, 0.0]
    runner.choose_token(first, 0.99, EOS_LOGIT, 7, window_logits)
    assert adapter.close_decision(first)["window_seconds"] == 1.28
    # The call is on this window's left boundary, so its response cannot wake the window at 0.32 s.
    assert stream_unit(adapter, identity, 1) is None
    early = stream_unit(adapter, identity, 2)
    assert early is not None
    assert state.window_start_seconds == pytest.approx(0.48)
    (span,) = early.unit_embedding_spans
    assert (span.start, span.end) == (0, 4)
    assert early.input_ids.tolist() == [104, 104, 104, 104, 21, 22]
    tokenizer.encode.assert_called_once_with("first\nsecond", add_special_tokens=False)
    runner.choose_token(early, 0.99, EOS_LOGIT, 7, window_logits)
    assert adapter.close_decision(early)["window_seconds"] == 1.28
    # A response available at or before the new start shortens the next window to the floor.
    following = stream_unit(adapter, identity, 3)
    assert following is not None
    assert following.input_ids.tolist() == [104, 104, 23]
    tokenizer.encode.assert_called_with("tool", add_special_tokens=False)
    assert state.pending_inputs == []
    adapter.close(identity)


def test_timed_input_waits_until_fixed_window_ends() -> None:
    tokenizer = Mock(spec=PreTrainedTokenizerBase)
    tokenizer.encode.return_value = [31]
    adapter = NexTickThinkerAdapter(
        make_runner().bundle,
        vocab_size=120,
        tokenizer=tokenizer,
        fixed_window_seconds=0.64,
    )
    identity = SessionIdentity("fixed")
    adapter.open(
        identity,
        OmniRequest(
            {"prompt_ids": [11], "timed_inputs": [{"at": 0.1, "text": "result"}]}
        ),
    )
    for sequence in range(3):
        assert stream_unit(adapter, identity, sequence) is None
    decision = stream_unit(adapter, identity, 3)
    assert decision is not None
    assert decision.input_ids.tolist() == [11, *([104] * 8), 31]
    tokenizer.encode.assert_called_once_with("result", add_special_tokens=False)
    adapter.close(identity)


@pytest.mark.parametrize(
    ("budget_milliseconds", "expected_seconds"),
    [(None, 0.32), (0.0, 0.16), (250.0, 0.64)],
)
def test_delay_budget_controls_the_next_window(
    tmp_path: Path, budget_milliseconds: float | None, expected_seconds: float
) -> None:
    config = NexTickPipelineConfig(
        model_path=str(tmp_path), delay_budget_ms=budget_milliseconds
    )
    budget_seconds = config.stage_factory_kwargs("thinker")["delay_budget_seconds"]
    assert budget_seconds is None or isinstance(budget_seconds, float)
    runner = make_runner()
    adapter = NexTickThinkerAdapter(
        runner.bundle, vocab_size=120, delay_budget_seconds=budget_seconds
    )
    decision = NexTickDecisionRequestData()
    window_logits = [0.0, -100.0, -100.0, -100.0, -100.0, 0.0]
    runner.choose_token(decision, 0.99, EOS_LOGIT, 7, window_logits)
    assert adapter.close_decision(decision)["window_seconds"] == expected_seconds
    assert runner.bundle.windows.delay_budget_seconds == 0.1


@pytest.mark.parametrize(
    (
        "base_milliseconds",
        "fixed_window_seconds",
        "speech_units",
        "generation_units",
        "expected_window_seconds",
    ),
    [
        (None, 0.16, [], [1, 2, 3, 4], 0.16),
        (None, 0.32, [], [2, 4], 0.32),
        (None, None, [], [1], 5.12),
        (None, None, [2], [1, 3], 5.12),
        (None, 0.64, [1, 2], [4], 0.64),
        (640, None, [1, 2], [4], 0.64),
        (160, 0.64, [1, 2], [4], 0.64),
    ],
)
def test_only_adaptive_windows_wake_on_speech(
    tmp_path: Path,
    base_milliseconds: int | None,
    fixed_window_seconds: float | None,
    speech_units: list[int],
    generation_units: list[int],
    expected_window_seconds: float,
) -> None:
    """Speech previously cut a fixed 640 ms window short and split its audio across decisions."""
    runner = make_runner()
    if base_milliseconds is None:
        window_logits = [0.0] * 5 + [20.0]
        expected_probabilities = [0.0] * 5 + [1.0]
    else:
        write_fixed_bundle(tmp_path, base_milliseconds)
        runner.bundle = NexTickBundle.load(tmp_path)
        window_logits = []
        expected_probabilities = []
    adapter = NexTickThinkerAdapter(
        runner.bundle,
        vocab_size=120,
        prompt_ids=[1, 2],
        fixed_window_seconds=fixed_window_seconds,
    )
    identity = SessionIdentity("schedule")
    request = OmniRequest(None)
    adapter.open(identity, request)
    frames = torch.arange(64, dtype=torch.float32).reshape(8, 8)
    consumed_frames = 0
    with get_context().override_server_args(page_size=1):
        for sequence in range(4):
            unit_number = sequence + 1
            end_frame = unit_number * 2
            chunk = TimedChunk(
                "audio", sequence * 160, 160, sequence, b"", format="pcm16"
            )
            payload = StagePayload(
                request_id=f"unit-{sequence}",
                request=request,
                data={
                    "frames": frames[end_frame - 2 : end_frame],
                    "unit_end_seconds": unit_number * 0.16,
                    "speech_flags": [unit_number in speech_units] * 2,
                    "is_last": False,
                },
            )
            preparation = adapter.prepare_unit(identity, chunk, payload)
            assert preparation.bypass_generation == (
                unit_number not in generation_units
            )
            if fixed_window_seconds is not None or base_milliseconds is not None:
                assert not adapter.states[identity].onset_seconds
            else:
                pass
            if preparation.bypass_generation:
                continue
            else:
                decision = adapter.build(identity, chunk, payload)
            (span,) = decision.unit_embedding_spans
            torch.testing.assert_close(
                span.input_embeds, frames[consumed_frames:end_frame]
            )
            consumed_frames = end_frame
            decision.output_ids.append(
                runner.choose_token(decision, 0.99, EOS_LOGIT, 7, window_logits)
            )
            record = adapter.close_decision(decision)
            assert record["window_seconds"] == expected_window_seconds
            assert record["window_probabilities"] == pytest.approx(
                expected_probabilities, abs=1e-7
            )
    adapter.close(identity)


@pytest.mark.parametrize("fail_decision", [False, True])
def test_thinker_warmup_releases_session_and_retained_tokens(
    fail_decision: bool,
) -> None:
    """Silent prefill used to skip decode warmup and leave its compilation to the first spoken token."""
    runner = make_runner()
    runner.embed_tokens = torch.nn.Embedding(120, 8, dtype=torch.bfloat16)
    adapter = NexTickThinkerAdapter(runner.bundle, vocab_size=120, prompt_ids=[1, 2])
    scheduler = NexTickThinkerScheduler.__new__(NexTickThinkerScheduler)
    scheduler.model_runner = runner
    scheduler.model_config = DenseModelConfig(vocab_size=120, context_len=64)
    scheduler.max_running_requests = 2
    scheduler.max_req_len = 63
    scheduler.outbox = Queue()
    scheduler.enable_overlap = False
    scheduler.async_pending = None
    scheduler.previous_pending_decode = None
    scheduler.running_batch = ScheduleBatch(reqs=[], batch_is_full=False)
    scheduler.session_bridge = bridge = ARSessionBridge(scheduler, adapter)
    identity = SessionIdentity("warmup")
    prefill = ScheduleBatch(reqs=[], batch_is_full=False)
    decode = ScheduleBatch(reqs=[], batch_is_full=False)

    def admit(payloads: list[StagePayload]) -> None:
        (payload,) = payloads
        assert scheduler.route_session_input(payload)
        assert identity in adapter.states
        assert payload.data["unit_end_seconds"] == 0.16
        assert payload.data["speech_flags"] == [False, False]
        assert payload.data["is_last"]
        assert payload.data["forced_token_ids"] == [runner.bundle.token_ids.pad]
        assert runner.bundle.token_ids.pad != CHUNK_EOS
        decision = scheduler.run_request_builder(payload, "thinker")
        assert isinstance(decision, NexTickDecisionRequestData)
        (span,) = decision.unit_embedding_spans
        torch.testing.assert_close(
            span.input_embeds, torch.zeros(2, 8, dtype=torch.bfloat16)
        )
        bridge.create_session_request(payload, decision)
        decision.req.omni_data = decision
        prefill.reqs.append(decision.req)

    def sample(batch: ScheduleBatch) -> GenerationBatchResult:
        (request,) = batch.reqs
        decision = request.omni_data
        assert isinstance(decision, NexTickDecisionRequestData)
        probability = 0.99 if batch is prefill else 0.1
        token = runner.choose_token(decision, probability, EOS_LOGIT, 7, WINDOW_LOGITS)
        assert not decision.is_cap_reached
        return GenerationBatchResult(next_token_ids=torch.tensor([token]))

    def finish(batch: ScheduleBatch, result: GenerationBatchResult) -> None:
        assert batch is scheduler.cur_batch
        (request,) = batch.reqs
        assert isinstance(result.next_token_ids, torch.Tensor)
        request.output_ids.append(result.next_token_ids.item())
        request.update_finish_state()
        if batch is prefill:
            assert not request.finished()
            assert request.output_ids[-1] == runner.bundle.token_ids.pad
            decode.reqs.append(request)
            return
        else:
            assert batch is decode and scheduler.last_batch is prefill
            assert request.finished() and request.output_ids[-1] == CHUNK_EOS
        scheduler.session_controller.get(identity.id).finish_req(request)
        bridge.complete(request.rid)
        # The session retains the prompt and decoded pad, leaving the chunk EOS for the next extend.
        retained_tokens = len(request.origin_input_ids) + 1
        (row,) = scheduler.req_to_token_pool.alloc_rows(1)
        scheduler.req_to_token_pool.write(
            (row, slice(0, retained_tokens)),
            scheduler.token_to_kv_pool_allocator.alloc(retained_tokens),
        )
        scheduler.tree_cache.session.slots[identity.id] = SessionSlot(
            kv=ReqKvInfo(
                req_pool_idx=row,
                kv_committed_len=retained_tokens,
                kv_allocated_len=retained_tokens,
            )
        )
        if fail_decision:
            scheduler.outbox.put(
                OutgoingMessage(request.rid, "error", RuntimeError("decision failed"))
            )
        else:
            scheduler.outbox.put(OutgoingMessage(request.rid, "result"))
        scheduler.outbox.put(OutgoingMessage(request.rid, "wakeup"))

    with get_context().override_server_args(page_size=1):
        pool = MHATokenToKVPool(
            size=64,
            page_size=1,
            dtype=torch.float32,
            head_num=1,
            head_dim=8,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        )
        scheduler.token_to_kv_pool_allocator = TokenToKVPoolAllocator(
            size=64, dtype=torch.float32, device="cpu", kvcache=pool, need_sort=False
        )
        scheduler.req_to_token_pool = ReqToTokenPool(
            size=2, max_context_len=64, device="cpu", enable_memory_saver=False
        )
        scheduler.tree_cache = UnifiedRadixCache(
            CacheInitParams(
                disable=True,
                req_to_token_pool=scheduler.req_to_token_pool,
                token_to_kv_pool_allocator=scheduler.token_to_kv_pool_allocator,
                page_size=1,
                tree_slots=tree_slots_of((ComponentType.FULL,)),
            )
        )
        scheduler.session_controller = SessionController(scheduler.tree_cache)
        with (
            patch.object(scheduler, "process_input_requests", side_effect=admit),
            patch.object(
                scheduler, "get_next_batch_to_run", side_effect=[prefill, decode]
            ),
            patch.object(scheduler, "run_batch", side_effect=sample) as forward,
            patch.object(scheduler, "process_batch_result", side_effect=finish),
            (
                pytest.raises(RuntimeError, match="decision failed")
                if fail_decision
                else nullcontext()
            ),
        ):
            scheduler.warm_up_serving_thread()
        assert forward.call_count == 2
        assert (
            not bridge.sessions
            and not bridge.units_by_request_id
            and not adapter.states
        )
        assert scheduler.session_controller.get(identity.id) is None
        assert not scheduler.tree_cache.session_records()
        assert scheduler.token_to_kv_pool_allocator.available_size() == 64
        assert scheduler.req_to_token_pool.available_size() == 2
        assert scheduler.cur_batch is scheduler.last_batch is None
        assert scheduler.outbox.empty()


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
