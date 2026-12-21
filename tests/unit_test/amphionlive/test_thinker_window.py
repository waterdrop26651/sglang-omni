# SPDX-License-Identifier: Apache-2.0
"""AmphionLive frame retention, retry, and tool admission on a CPU Thinker."""

from pathlib import Path
from typing import Literal
from unittest.mock import Mock

import pytest
import torch
from pydantic import ValidationError

from sglang_omni.admission import ContextExhaustedError
from sglang_omni.models.amphionlive.config import AmphionLiveWindow
from sglang_omni.models.amphionlive.engine_builder import (
    AmphionLiveThinkerEngineBuilder,
)
from sglang_omni.models.amphionlive.fusion import DuplexHeads
from sglang_omni.models.amphionlive.prefill_fusion import (
    AmphionLiveUnitRequestData,
    materialize_prefill_fusion_batch,
    slice_fusion_suffix,
)
from sglang_omni.models.amphionlive.session_adapters import AmphionLiveThinkerAdapter
from sglang_omni.models.amphionlive.spec import AmphionLiveSpec
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.scheduling.sglang_backend.ar_session import SessionUnit
from sglang_omni.scheduling.sglang_backend.history_cut import HistoryCut

SESSION = SessionIdentity("window")


def open_thinker(mode: Literal["off", "basic"] = "basic") -> AmphionLiveThinkerAdapter:
    spec = AmphionLiveSpec(
        model_dir=Path("."),
        model_type="qwen3_5_text",
        hidden_size=8,
        vocab_size=32,
        pad_id=0,
        im_start_id=1,
        im_end_id=2,
        tool_open_id=3,
        tool_close_id=4,
        encoder_dim=8,
        fusion_dim=8,
        fusion_window_frames=3,
    )
    heads = DuplexHeads(
        hidden_size=spec.hidden_size,
        encoder_dimension=spec.encoder_dim,
        fusion_dimension=spec.fusion_dim,
        fusion_window_frames=spec.fusion_window_frames,
        open_user_norm=False,
        yield_audio=None,
    ).eval()
    model = Mock()
    model.get_input_embeddings.return_value = torch.nn.Embedding(32, 8)
    layout = Mock(header_ids=[1])
    layout.system_token_ids.return_value = [5, 6, 7, 8]
    layout.message_token_ids.side_effect = lambda role, text: [9] * len(text)
    adapter = AmphionLiveThinkerAdapter(
        model,
        heads,
        spec=spec,
        layout=layout,
        tokenizer=Mock(bos_token_id=0),
        context_length=1024,
        prefill_coalesce_wait_ms=0,
        window=AmphionLiveWindow(
            sliding_window_mode=mode, window_high_tokens=16, window_low_tokens=13
        ),
        cos_sin_cache=torch.zeros(16, 8) if mode == "basic" else None,
    )
    scheduler = Mock()
    scheduler.tree_cache.session_records.return_value = {
        SESSION.id: Mock(holds_kv=True)
    }
    adapter.bind_scheduler(scheduler)
    request = OmniRequest(None)
    opening = adapter.open(SESSION, request)
    assert opening is not None
    prefix = adapter.build(SESSION, opening, StagePayload("open", request, None))
    adapter.result(SESSION, prefix)
    return adapter


def build_frame(
    adapter: AmphionLiveThinkerAdapter, chunk: TimedChunk, insert_tokens: int
) -> AmphionLiveUnitRequestData:
    payload = StagePayload(
        f"frame-{chunk.seq}",
        OmniRequest(None),
        {
            "encoder_frame": torch.zeros(8),
            "is_listening_speech": False,
            "is_talking_over_speech": False,
            "insert": (
                {"role": "tool", "text": "x" * insert_tokens} if insert_tokens else None
            ),
        },
    )
    assert not adapter.prepare_unit(SESSION, chunk, payload).bypass_generation
    return adapter.build(SESSION, chunk, payload)


def prefill(
    adapter: AmphionLiveThinkerAdapter, unit: AmphionLiveUnitRequestData
) -> None:
    materialize_prefill_fusion_batch(
        [unit],
        embed_layer=adapter.model.get_input_embeddings(),
        heads=adapter.heads,
        pad_token_id=adapter.spec.pad_token_id,
        fusion_history_frames=adapter.fusion_history_frames,
    )


def test_cuts_keep_the_system_and_whole_frames_across_an_abort() -> None:
    """The carried token can push a prompt from 16 to 17. Aborting that append keeps the cut and discards only the new frame."""
    adapter = open_thinker()
    state = adapter.states[SESSION]
    for index, insert_tokens in enumerate((3, 1, 3, 0, 2, 0)):
        chunk = TimedChunk("audio", index * 80, 80, index, b"")
        unit = build_frame(adapter, chunk, insert_tokens)
        cut = adapter.plan_history_cut(SESSION, unit, state.position_count + 1, 500)
        if index in (3, 5):
            assert cut == HistoryCut(((4, 8),))
            before = torch.cat(state.fusion_rows)
            adapter.on_history_cut(SESSION, cut)
            if index == 3:
                prefill(adapter, unit)
                adapter.on_abort(
                    SESSION,
                    SessionUnit(
                        request_id=unit.req.rid,
                        session_identity=SESSION,
                        stages=("thinker",),
                        chunk=chunk,
                    ),
                )
                unit = build_frame(adapter, chunk, 0)
                assert (
                    adapter.plan_history_cut(
                        SESSION, unit, state.position_count + 1, 500
                    )
                    is None
                )
            else:
                pass
            assert state.dropped_positions == (4 if index == 3 else 8)
            assert state.position_count == 12
            kept = torch.cat(slice_fusion_suffix(state, 0, 12))
            assert torch.equal(kept, torch.cat([before[:4], before[8:]]))
        else:
            assert cut is None
        prefill(adapter, unit)
        if index == 1:
            # note (wangzihao): Two tool decode steps extend this frame in separate tensors after its two prefill positions.
            state.fusion_rows.extend([torch.ones(1, 8), torch.full((1, 8), 2.0)])
            state.position_count += 2
        else:
            pass
        adapter.result(SESSION, unit)
    assert state.position_count == 13


@pytest.fixture
def two_frame_thinker() -> AmphionLiveThinkerAdapter:
    adapter = open_thinker()
    for index in range(2):
        unit = build_frame(adapter, TimedChunk("audio", index * 80, 80, index, b""), 3)
        prefill(adapter, unit)
        adapter.result(SESSION, unit)
    return adapter


def test_capacity_cut_needs_retained_kv_and_cannot_drop_the_latest_frame(
    two_frame_thinker: AmphionLiveThinkerAdapter,
) -> None:
    adapter = two_frame_thinker
    unit = build_frame(adapter, TimedChunk("audio", 160, 80, 2, b""), 0)
    with pytest.raises(ContextExhaustedError, match="complete"):
        adapter.plan_history_cut(SESSION, unit, 13, 8)
    cut = adapter.plan_history_cut(SESSION, unit, 13, 9)
    assert cut == HistoryCut(((4, 8),))
    records = adapter.scheduler.tree_cache.session_records()
    records[SESSION.id].holds_kv = False
    with pytest.raises(ContextExhaustedError, match="KV"):
        adapter.plan_history_cut(SESSION, unit, 13, 9)
    records[SESSION.id].holds_kv = True
    adapter.on_history_cut(SESSION, cut)
    records.clear()
    with pytest.raises(ContextExhaustedError, match="KV"):
        adapter.plan_history_cut(SESSION, unit, 9, 500)


def test_tool_insert_reserves_the_carried_token_without_losing_queued_text(
    two_frame_thinker: AmphionLiveThinkerAdapter,
) -> None:
    """Dropping one old frame frees room for seven tool tokens and the carry, with no room for another insert."""
    adapter = two_frame_thinker
    chunk = TimedChunk("audio", 160, 80, 2, b"")
    for length in (7, 1):
        payload = StagePayload(
            f"tool-{length}",
            OmniRequest(None),
            {"encoder_frame": None, "insert": {"role": "tool", "text": "x" * length}},
        )
        assert adapter.prepare_unit(SESSION, chunk, payload).bypass_generation
    assert payload.data == {"tool_output_rejected": True}
    unit = build_frame(adapter, chunk, 0)
    assert len(unit.req.origin_input_ids) == 7
    assert adapter.plan_history_cut(SESSION, unit, 13, 500) == HistoryCut(((4, 8),))


def test_off_keeps_the_original_context_budget() -> None:
    adapter = open_thinker("off")
    unit = build_frame(adapter, TimedChunk("audio", 0, 80, 0, b""), 16)
    assert adapter.plan_history_cut(SESSION, unit, 5, 500) is None
    prefill(adapter, unit)
    assert adapter.states[SESSION].position_count == 21
    assert adapter.states[SESSION].frame_starts is None


@pytest.mark.parametrize("low,high", [(0, 16), (16, 16), (17, 16)])
def test_window_rejects_invalid_watermarks(low: int, high: int) -> None:
    with pytest.raises(ValidationError, match="window_low_tokens"):
        AmphionLiveWindow(
            sliding_window_mode="basic", window_low_tokens=low, window_high_tokens=high
        )


def test_window_reserves_a_successor_for_the_first_frame() -> None:
    adapter = open_thinker()
    state = adapter.states[SESSION]
    assert not adapter.queue_insert_if_present(
        state, {"insert": {"role": "tool", "text": "x" * 11}}
    )
    assert state.pending_inserts == []
    first = build_frame(adapter, TimedChunk("audio", 0, 80, 0, b""), 10)
    prefill(adapter, first)
    adapter.result(SESSION, first)
    second = build_frame(adapter, TimedChunk("audio", 80, 80, 1, b""), 0)
    assert adapter.plan_history_cut(SESSION, second, 16, 500) is None


def test_paused_frames_keep_speech_flags_on_the_absolute_audio_clock() -> None:
    adapter = open_thinker()
    state = adapter.states[SESSION]
    state.idle_pause = True
    for index in range(400):
        state.trim_vad_history(user_frame_lag=1)
        state.block_listening.append(index % 2 == 0)
        state.block_talking_over.append(index >= 397)
        state.frame_index += 1
    assert 0 < state.first_block < state.frame_index
    assert len(state.block_listening) == len(state.block_talking_over) < 130
    assert state.is_speech_at(398)
    assert not state.is_speech_at(399)
    assert not state.is_speech_at(state.first_block - 1, over_reply=True)
    assert state.user_speech_run(400, 1, 3) == 3


def test_concurrent_windows_reserve_decode_and_admission_space_per_session() -> None:
    adapter = open_thinker()
    builder = AmphionLiveThinkerEngineBuilder(
        adapter.spec,
        max_open_sessions=4,
        quantization=None,
        enable_prefill_cuda_graph=False,
        prefill_coalesce_wait_ms=0,
        window=adapter.window,
    )
    builder.layout = adapter.layout
    _, burst = adapter.next_frame_token_counts(adapter.states[SESSION])
    builder.context_length = adapter.window.window_high_tokens + burst
    defaults = builder.generation_defaults(dtype="bfloat16")
    assert defaults["max_total_tokens"] == 4 * (builder.context_length + 3)
    builder.context_length -= 1
    with pytest.raises(ValueError, match="exceeding context length"):
        builder.generation_defaults(dtype="bfloat16")
