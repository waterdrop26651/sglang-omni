# SPDX-License-Identifier: Apache-2.0
"""Unit and GPU parity tests for AmphionLive Stage 1 fusion and Thinker."""

from __future__ import annotations

import os
import queue
import statistics
import threading
from collections.abc import Iterable
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from unittest.mock import Mock, create_autospec

import pytest
import torch
from pydantic import ValidationError
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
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
    TurnCursorState,
    build_hybrid_decode_cuda_graph_bs,
    build_prefill_token_buckets,
    check_context_window_kv_cache,
    checked_tool_call,
    create_thinker_scheduler,
    is_duplex_head_weight_name,
    materialize_prefill_fusion_batch,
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
SMALL_WINDOW = AmphionLiveContextWindowConfig(
    window_high_tokens=256, window_low_tokens=128
)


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


def make_test_spec(
    *,
    model_type: ModelArchitectureType = "qwen3",
    hidden_size: int = 32,
    encoder_dim: int = 16,
) -> AmphionLiveSpec:
    return AmphionLiveSpec(
        model_dir=Path("."),
        model_type=model_type,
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
        cursor=TurnCursorState(prev_token_id=0),
    )
    # Bias window opens 2..5 frames after the user stops speaking and closes on mark_answered.
    state.cursor.block_listening = [
        True,
        True,
        False,
        False,
        False,
        False,
        False,
        False,
    ]
    state.cursor.block_talking_over = [
        False,
        False,
        False,
        True,
        True,
        True,
        False,
        False,
    ]
    assert not state.is_bias_open(1, user_frame_lag=1)
    assert not state.is_bias_open(2, user_frame_lag=1)
    assert not state.is_bias_open(3, user_frame_lag=1)
    assert state.is_bias_open(4, user_frame_lag=1)
    assert state.is_bias_open(7, user_frame_lag=1)
    assert not state.is_bias_open(8, user_frame_lag=1)
    state.mark_answered()
    assert not state.is_bias_open(4, user_frame_lag=1)

    # Windowed yield holds when user speech < min_user_speech_frames and fires once confirmed.
    state.cursor.active_reply = ActiveReplyState(reply_id=1, start_frame=2)
    state.cursor.frame_index = 4
    fires_held, score_held = state.advance_yield_decision(
        0.06, speaking=True, consumed=False, user_run=1
    )
    assert not fires_held
    assert score_held == pytest.approx(0.06)
    assert state.cursor.yield_pending
    assert state.cursor.yields_held == 1

    state.cursor.frame_index = 5
    fires_confirmed, _ = state.advance_yield_decision(
        0.01, speaking=True, consumed=False, user_run=3
    )
    assert fires_confirmed
    assert not state.cursor.yield_pending

    # Replay barge-in collects only open-slot user embeddings from speech onset.
    for frame_idx in range(2, 7):
        state.cursor.recent_users.append(
            (frame_idx, torch.full((1, 1, 8), float(frame_idx)), frame_idx == 2)
        )
    replayed = state.collect_barge_frames(
        6, user_frame_lag=1, reply=state.cursor.active_reply
    )
    assert replayed is not None
    assert len(replayed) == 3
    assert [int(tensor[0, 0, 0].item()) for tensor in replayed] == [4, 5, 6]


def make_session_adapter(
    model_type: ModelArchitectureType = "qwen3",
) -> AmphionLiveThinkerAdapter:
    spec = make_test_spec(model_type=model_type)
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
    state.cursor.quiet_frames_since_reply = IDLE_PAUSE_QUIET_FRAMES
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
    assert state.cursor.frame_index == 1
    assert (state.cursor.block_listening, state.cursor.block_talking_over) == (
        [False],
        [False],
    )

    state.cursor.active_reply = ActiveReplyState(
        reply_id=7, start_frame=1, token_ids=[23]
    )
    eos = route(TimedChunk("audio", 80, 0, 1, b"", eos=True), None)
    assert eos.data["eos"] and eos.data["reply_finished"]
    assert eos.data["reply_id"] == 7
    assert eos.data["reply_text"] == "t23"
    assert eos.data["reply_done_reason"] == "session_end"
    assert state.cursor.active_reply is None


def test_context_refusal_preserves_pending_frame_inputs() -> None:
    adapter = make_session_adapter()
    identity = SessionIdentity("context-limit")
    adapter.open(identity, OmniRequest(None, params={"system_ids": [1]}))
    state = adapter.states[identity]
    state.cursor.position_count = adapter.context_length
    replay = [torch.zeros(1, 2, adapter.spec.hidden_size)]
    state.cursor.pending_replay_users = replay
    state.cursor.pending_barge_frames = replay
    state.cursor.pending_inserts.append([23, 24])
    state.cursor.prev_token_id = adapter.spec.im_start_token_id
    payload = StagePayload(
        "frame",
        OmniRequest(None),
        {"encoder_frame": torch.zeros(adapter.spec.encoder_dim)},
    )
    with pytest.raises(ValueError, match="context limit"):
        adapter.build(identity, TimedChunk("audio", 0, 80, 0, b"pcm"), payload)
    assert (
        state.cursor.pending_replay_users is replay
        and state.cursor.pending_barge_frames is replay
    )
    assert state.cursor.pending_inserts == [[23, 24]]
    assert not state.cursor.block_listening and not state.cursor.block_talking_over
    assert not state.cursor.is_open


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
    assert adapter.states[sid].cursor.pending_inserts == [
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
    assert (state.cursor.block_listening, state.cursor.block_talking_over) == (
        [False],
        [False],
    )
    eos_chunk = TimedChunk("audio", 80.0, 0.0, 2, b"", format="pcm16", eos=True)
    eos_payload = StagePayload(
        "eos", OmniRequest(None), {"encoder_frame": None, "eos": True}
    )
    assert adapter.prepare_unit(sid, eos_chunk, eos_payload).bypass_generation
    completed_eos = adapter.complete_without_generation(sid, eos_chunk, eos_payload)
    assert isinstance(completed_eos.data, dict)
    assert completed_eos.data["eos"] is True
    suffix = slice_fusion_suffix(
        state, cached_positions=0, uncached_positions=state.cursor.position_count
    )
    assert sum(int(block.shape[0]) for block in suffix) == state.cursor.position_count
    assert unit_req.input_ids is not None
    assert unit_req.input_ids.numel() == state.cursor.position_count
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
    adapter = make_frame_adapter()
    with torch.no_grad():
        adapter.heads.fusion.residual_scale.fill_(0.25)
        adapter.heads.fusion.open_user_scale.fill_(0.15)
    pairs = [
        (SessionIdentity(f"batch-{i}"), SessionIdentity(f"solo-{i}")) for i in range(3)
    ]
    for pair in pairs:
        for identity in pair:
            adapter.open(identity, OmniRequest(None, params={"mode": "qa"}))
    frames = torch.randn(3, 4, 16)
    for step in range(4):
        batched = []
        for index, pair in enumerate(pairs):
            for identity in pair:
                payload = frame_payload(identity, step)
                payload.data["encoder_frame"] = frames[index, step]
                if step == 2 and index == 1:
                    adapter.states[identity].cursor.yield_consumed = True
                else:
                    pass
                unit = adapter.build(identity, frame_chunk(step), payload)
                if identity == pair[0]:
                    batched.append(unit)
                else:
                    prefill_units(adapter, [unit])
                    adapter.result(identity, unit)
        prefill_units(adapter, batched)
        for (batch, solo), unit in zip(pairs, batched, strict=True):
            adapter.result(batch, unit)
            actual, expected = adapter.states[batch], adapter.states[solo]
            count = actual.cursor.position_count
            assert count == expected.cursor.position_count
            torch.testing.assert_close(
                torch.cat(slice_fusion_suffix(actual, 0, count)),
                torch.cat(slice_fusion_suffix(expected, 0, count)),
                atol=1e-5,
                rtol=1e-5,
            )


def test_open_prefix_and_burst_rows_match_unsplit_session() -> None:
    """The split prompt preserves positions, fusion inputs and the audio carrier across burst steps."""
    spec = make_test_spec(model_type="qwen3_5_text")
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
    assert adapter.states[split].cursor.frame_index == 0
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
    assert baseline.cursor.position_count == state.cursor.position_count == 4
    assert torch.equal(
        torch.cat(slice_fusion_suffix(state, 0, state.cursor.position_count)),
        torch.cat(slice_fusion_suffix(baseline, 0, baseline.cursor.position_count)),
    )
    assert torch.equal(state.cursor.fusion_history, baseline.cursor.fusion_history)
    assert len(slice_fusion_suffix(state, 3, 1)[0]) == 1
    runner = AmphionLiveThinkerRunner.__new__(AmphionLiveThinkerRunner)
    runner.embedding_layer = Mock(return_value=model.embeddings)
    runner.backbone_model = Mock()
    runner.heads = heads
    runner.fusion_history_len = adapter.fusion_history_len
    history = baseline.cursor.fusion_history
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
            assert torch.equal(state.cursor.fusion_history, history)
    adapter.close(split)
    assert split not in adapter.states


def test_engine_builder_prefill_cuda_graph_policy() -> None:
    """Engine builder toggles prefill CUDA graph for dense Qwen3 and falls back on hybrid Qwen3.5."""
    dense_spec = make_test_spec()
    hybrid_spec = make_test_spec(model_type="qwen3_5_text")
    assert build_prefill_token_buckets(1) == [1, 25]
    assert build_prefill_token_buckets(10) == [1, 2, 4, 8, 10, 25, 50]

    dense_on = AmphionLiveThinkerEngineBuilder(
        dense_spec,
        max_open_sessions=16,
        enable_prefill_cuda_graph=True,
        context_window=WINDOW_OFF,
    ).generation_defaults(dtype="bfloat16")
    assert dense_on["disable_cuda_graph"] is False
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
    adapter = make_frame_adapter()
    adapter.prefill_coalesce_wait_ms = 10.0
    fake_scheduler = ar_session_scheduler()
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

    adapter.states[sid_c].cursor.is_idle_paused = True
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
    forced.session_state.cursor.force_voice_blocks = (
        forced.session_state.force_min_speech_blocks
    )
    forced.session_state.cursor.force_last_voice_frame = 1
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
        state.cursor.fusion_history = history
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
        assert torch.equal(state.cursor.fusion_history, history)
        assert unit.phase == "decision_word"
    assert state.cursor.position_count == 10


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
                assert state.cursor.deferred_opening is None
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
        state.cursor.is_open = False
        runner.finalize_frame_transition(unit, state, adapter.spec.im_end_token_id)
    else:
        assert state.cursor.prev_token_id == token_id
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
        state.cursor.quiet_frames_since_reply = IDLE_PAUSE_QUIET_FRAMES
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
        state.cursor.block_talking_over[0] = True
    else:
        pass
    runner.step_frame_phase(
        following, state, 32 if ending == "word" else adapter.spec.pad_token_id, 0.0
    )
    frame = adapter.result(identity, following).data
    assert state.cursor.deferred_opening is None and frame["frame_index"] == 1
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
    adapter = make_frame_adapter()
    spec = adapter.spec
    runner = make_frame_runner(adapter)
    sid = SessionIdentity("post-im-end-yield")
    adapter.open(sid, OmniRequest(inputs=None, params={"mode": "qa"}))
    state = adapter.states[sid]
    state.cursor.active_reply = ActiveReplyState(
        reply_id=1,
        start_frame=2,
        token_ids=[10],
        text_finished=False,
        speech_pending=False,
    )
    state.cursor.frame_index = 4
    state.cursor.block_listening = [False, False, True, True, True, True, True]
    state.cursor.block_talking_over = [False, False, True, True, True, True, True]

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
    assert state.cursor.active_reply is not None
    assert state.cursor.active_reply.text_finished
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
    assert state.cursor.active_reply is None
    assert state.cursor.yield_consumed
    assert not state.talker_speaking
    assert 1 in state.cursor.yielded_reply_ids


def test_talker_speaking_false_retires_finished_reply_and_preserves_newer_reply() -> (
    None
):
    """Talker-done control retires only the matching finished reply and keeps Thinker-only parity."""
    adapter = make_frame_adapter()
    spec = adapter.spec
    runner = make_frame_runner(adapter)
    sid = SessionIdentity("talker-speaking-retire")
    adapter.open(sid, OmniRequest(inputs=None, params={"mode": "qa"}))
    state = adapter.states[sid]
    state.cursor.block_listening = [True] * 10
    state.cursor.block_talking_over = [True] * 10

    # Thinker-only mode (talker_speaking never set True): im_end closes active_reply immediately.
    state.cursor.active_reply = ActiveReplyState(
        reply_id=1, start_frame=1, token_ids=[10], speech_pending=False
    )
    state.cursor.frame_index = 2
    solo_unit = AmphionLiveUnitRequestData(
        session_state=state,
        frame_index=2,
        is_closed_slot=False,
        yield_consumed=False,
    )
    runner.step_frame_phase(solo_unit, state, spec.im_end_token_id, yield_prob=0.0)
    assert state.cursor.active_reply is None

    # Full pipeline: talker_speaking=False with matching reply_id retires finished reply.
    state.cursor.active_reply = ActiveReplyState(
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
    assert state.cursor.active_reply is not None
    assert state.cursor.active_reply.reply_id == 2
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
    assert state.cursor.active_reply is None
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
    sliding_window_mode: Literal["basic", "off"],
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


def neox_rotary_embedding(width: int = 64) -> RotaryEmbedding:
    # note (wangzihao): The CPU RotaryEmbedding constructor imports vLLM kernels.
    rotary = RotaryEmbedding.__new__(RotaryEmbedding)
    torch.nn.Module.__init__(rotary)
    rotary.head_size = 128
    rotary.rotary_dim = width
    rotary.is_neox_style = True
    rotary.position_start = 0
    angles = torch.outer(
        torch.arange(16), 1_000_000.0 ** (-torch.arange(0, width, 2) / width)
    )
    rotary.cos_sin_cache = torch.cat((angles.cos(), angles.sin()), dim=-1)
    return rotary


def make_frame_adapter(
    window: AmphionLiveContextWindowConfig = WINDOW_OFF,
    model_type: ModelArchitectureType = "qwen3",
) -> AmphionLiveThinkerAdapter:
    spec = make_test_spec(model_type=model_type)
    tokenizer = WordChatTokenizer(bos_token_id=0)
    return AmphionLiveThinkerAdapter(
        MinimalBackboneDouble(vocab_size=spec.vocab_size, hidden_size=spec.hidden_size),
        DuplexHeads(
            hidden_size=spec.hidden_size,
            encoder_dim=spec.encoder_dim,
            fusion_dim=spec.fusion_dim,
            fusion_window_frames=spec.fusion_window_frames,
            open_user_norm=spec.open_user_norm,
            yield_audio=spec.yield_audio,
        ).eval(),
        spec=spec,
        layout=make_test_layout(tokenizer),
        tokenizer=tokenizer,
        context_length=DEFAULT_CONTEXT_LENGTH,
        default_idle_pause=False,
        context_window=window,
        rotary_embedding=(
            neox_rotary_embedding() if window.sliding_window_mode == "basic" else None
        ),
    )


def make_frame_runner(adapter: AmphionLiveThinkerAdapter) -> AmphionLiveThinkerRunner:
    worker = Mock(gpu_id=0)
    model = Mock(spec=AmphionLiveQwen3ForCausalLM)
    model.get_input_embeddings.return_value = adapter.model.get_input_embeddings()
    worker.model_runner.model = model
    return AmphionLiveThinkerRunner(
        worker,
        Mock(),
        spec=adapter.spec,
        heads=adapter.heads,
        layout=adapter.layout,
        tokenizer=adapter.tokenizer,
    )


def prefill_units(
    adapter: AmphionLiveThinkerAdapter, units: list[AmphionLiveUnitRequestData]
) -> None:
    materialize_prefill_fusion_batch(
        units,
        embed_layer=adapter.model.get_input_embeddings(),
        heads=adapter.heads,
        pad_token_id=adapter.spec.pad_token_id,
        fusion_history_len=adapter.fusion_history_len,
    )


def frame_chunk(frame_index: int) -> TimedChunk:
    return TimedChunk(
        "audio", frame_index * 80.0, 80.0, frame_index, b"", format="pcm16", eos=False
    )


def frame_payload(
    session_identity: SessionIdentity, frame_index: int, *, insert_words: int = 0
) -> StagePayload:
    operation = SessionOperation(
        "append", session_identity, ("thinker",), frame_chunk(frame_index)
    )
    return StagePayload(
        f"{session_identity.id}-{frame_index}",
        OmniRequest(None, metadata={SESSION_METADATA_KEY: operation.to_dict()}),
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
    adapter: AmphionLiveThinkerAdapter,
    session_identity: SessionIdentity,
    frame_index: int,
    *,
    insert_words: int = 0,
) -> AmphionLiveUnitRequestData:
    """Queue an optional insert and build one frame unit as the session bridge does."""
    chunk = frame_chunk(frame_index)
    payload = frame_payload(session_identity, frame_index, insert_words=insert_words)
    assert not adapter.prepare_unit(session_identity, chunk, payload).bypass_generation
    return adapter.build(session_identity, chunk, payload)


def finish_frame_unit(
    adapter: AmphionLiveThinkerAdapter,
    session_identity: SessionIdentity,
    unit: AmphionLiveUnitRequestData,
) -> None:
    prefill_units(adapter, [unit])
    adapter.result(session_identity, unit)


def bridge_history_length(state: AmphionLiveSessionState) -> int:
    """Include the last sampled token carried into the next prompt."""
    return 0 if state.cursor.position_count == 0 else state.cursor.position_count + 1


@pytest.mark.parametrize(
    ("variant", "high", "low"),
    [("9b", 12288, 8192), ("4b", 4096, 2560), ("1_7b", 4096, 2560)],
)
def test_variant_window_reaches_factory_and_limits_context(
    monkeypatch: pytest.MonkeyPatch, variant: str, high: int, low: int
) -> None:
    spec = make_test_spec(model_type="qwen3_5_text" if variant == "9b" else "qwen3")
    monkeypatch.setattr(AmphionLiveSpec, "from_model_dir", Mock(return_value=spec))
    build = create_autospec(AmphionLiveThinkerEngineBuilder.build, return_value=Mock())
    monkeypatch.setattr(AmphionLiveThinkerEngineBuilder, "build", build)
    config = Variants[variant](
        model_path="unused", window={"sliding_window_mode": "basic"}
    )
    create_thinker_scheduler("unused", **config.stage_factory_kwargs("thinker"))
    builder = build.call_args.args[0]
    window = builder.context_window
    assert (window.window_high_tokens, window.window_low_tokens) == (high, low)
    builder.layout = make_test_layout(MinimalChatTokenizer())
    assert (
        builder.generation_defaults(dtype="bfloat16")["max_total_tokens"]
        > config.max_sessions * high
    )
    builder.context_length = high
    with pytest.raises(ValueError, match="exceed"):
        builder.generation_defaults(dtype="bfloat16")
    create_thinker_scheduler("unused", window_low_tokens=1024)
    direct = build.call_args.args[0].context_window
    assert (direct.window_high_tokens, direct.window_low_tokens) == (high, 1024)


@pytest.mark.parametrize("difference", ["none", "values", "width", "layout", "offset"])
def test_window_requires_shared_neox_cache(
    monkeypatch: pytest.MonkeyPatch,
    difference: Literal["none", "values", "width", "layout", "offset"],
) -> None:
    """Layers with equal cache shapes but different rotations would corrupt retained keys."""
    monkeypatch.setattr(DuplexHeads, "from_spec", Mock())
    model = torch.nn.Module()
    model.config = SimpleNamespace(hidden_size=32)
    model.get_input_embeddings = lambda: torch.nn.Embedding(4, 32)
    second = neox_rotary_embedding(32 if difference == "width" else 64)
    second.is_neox_style = difference != "layout"
    second.position_start = int(difference == "offset")
    if difference == "values":
        second.cos_sin_cache[1, 0] += 1
    else:
        pass
    model.layers = torch.nn.ModuleList([neox_rotary_embedding(), second])
    builder = AmphionLiveThinkerEngineBuilder(
        make_test_spec(model_type="qwen3_5_text"), context_window=SMALL_WINDOW
    )
    builder.tokenizer = WordChatTokenizer()
    builder.layout = make_test_layout(builder.tokenizer)
    if difference == "none":
        builder.make_adapters(model)
        assert builder.adapter.rotary_embedding is model.layers[0]
    else:
        with pytest.raises(ValueError, match="RoPE"):
            builder.make_adapters(model)


def test_window_watermarks_too_close_to_hold_a_cut_are_refused() -> None:
    with pytest.raises(ValidationError, match="window_low_tokens"):
        AmphionLiveContextWindowConfig(window_high_tokens=512, window_low_tokens=448)
    AmphionLiveContextWindowConfig(
        sliding_window_mode="off", window_high_tokens=512, window_low_tokens=448
    )


@pytest.mark.parametrize(
    ("hybrid", "kv_cache_layout", "tokens", "refusal"),
    [
        (False, "nhd", 64, None),
        (True, "nhd", 64, None),
        (False, "nhd", 63, "fewer than the 64"),
        (False, "hnd", 64, "NHD layout"),
    ],
)
def test_window_checks_attention_pool(
    hybrid: bool,
    kv_cache_layout: Literal["nhd", "hnd"],
    tokens: int,
    refusal: str | None,
) -> None:
    pool = MHATokenToKVPool(
        size=64,
        page_size=1,
        dtype=torch.bfloat16,
        head_num=2,
        head_dim=128,
        layer_num=2,
        device="cpu",
        enable_memory_saver=False,
        kv_cache_layout=kv_cache_layout,
    )
    if hybrid:
        cache = HybridLinearKVPool.__new__(HybridLinearKVPool)
        cache.full_kv_pool = pool
    else:
        cache = pool
    assert attention_kv_cache(cache) is pool
    with pytest.raises(ValueError, match=refusal) if refusal else nullcontext():
        check_context_window_kv_cache(pool, pool_tokens=tokens, required_pool_tokens=64)


def frame_admission_scheduler(
    adapter: AmphionLiveThinkerAdapter, *identities: SessionIdentity
) -> OmniScheduler[AmphionLiveUnitRequestData]:
    """Seed two completed frames so a 100-word insert crosses the high watermark."""
    scheduler = ar_session_scheduler()
    scheduler.early_request_builds = False
    scheduler.request_build_executor = None
    scheduler.max_queued_requests = None
    scheduler.max_req_len = DEFAULT_CONTEXT_LENGTH
    scheduler.model_config = SimpleNamespace(vocab_size=128)
    scheduler.enable_priority_scheduling = False
    scheduler.abort_on_priority_when_disabled = False
    scheduler.draft_worker = None
    scheduler.enable_plain_fallback = False
    scheduler.max_req_input_len = DEFAULT_CONTEXT_LENGTH - 1
    scheduler.max_new_tokens_limit = None
    scheduler.req_to_token_pool = SimpleNamespace(free_slots=[1, 2, 3])
    scheduler.token_to_kv_pool_allocator = SimpleNamespace(
        page_size=1, available_size=lambda: DEFAULT_CONTEXT_LENGTH
    )
    scheduler.tree_cache.evictable_size = lambda: 0
    bridge = ARSessionBridge(scheduler, adapter)
    scheduler.session_bridge = bridge
    sessions = {
        identity.id: Session(0, identity.id, streaming=True) for identity in identities
    }
    scheduler.session_controller.get.side_effect = sessions.get
    for identity in identities:
        bridge.sessions[identity.id] = BridgeSession(session_identity=identity)
        if adapter.spec.is_hybrid_backbone:
            adapter.result(identity, open_hybrid_session(adapter, identity))
        else:
            adapter.open(identity, OmniRequest(None, params={"mode": "qa"}))
        for frame_index, insert_words in enumerate((160, 0)):
            unit = build_frame_unit(
                adapter, identity, frame_index, insert_words=insert_words
            )
            finish_frame_unit(adapter, identity, unit)
        positions = adapter.states[identity].cursor.position_count
        request = adapter.make_request(frame_payload(identity, 1), [1] * positions, 1)
        request.output_ids = [2]
        request.full_untruncated_fill_ids = request.origin_input_ids[:]
        sessions[identity.id].finish_req(request)
    return scheduler


@pytest.mark.parametrize(
    ("cut", "ranks", "paused", "stop"),
    [
        (True, 1, False, False),
        (False, 1, False, False),
        (True, 2, False, False),
        (True, 1, True, False),
        (True, 1, False, True),
    ],
)
def test_cut_wave_admission(cut: bool, ranks: int, paused: bool, stop: bool) -> None:
    adapter = make_frame_adapter(SMALL_WINDOW)
    first_id, sibling_id = SessionIdentity("first"), SessionIdentity("sibling")
    scheduler = frame_admission_scheduler(adapter, first_id, sibling_id)
    scheduler.running = True
    scheduler.idle_wait_message = None
    scheduler.tp_size = ranks
    scheduler.pause_state = SimpleNamespace(paused=paused)
    scheduler.session_bridge.has_cut_since_last_drain = True
    first = frame_payload(first_id, 2, insert_words=100 if cut else 0)
    sibling = frame_payload(sibling_id, 2)
    admit = scheduler.process_input_requests

    def admit_with_arrival(requests: list[StagePayload]) -> None:
        if requests[0] is first:
            scheduler.inbox.put(
                IncomingMessage(
                    request_id=sibling.request_id, type="new_request", data=sibling
                )
            )
            if stop:
                scheduler.inbox.put(IncomingMessage(request_id="", type="stop"))
            else:
                pass
        else:
            pass
        admit(requests)

    scheduler.process_input_requests = admit_with_arrival
    if stop:
        scheduler.increment_scheduler_iterations = Mock()
        scheduler.process_admin_requests = Mock()
        scheduler.run_normal_batch = Mock(
            side_effect=AssertionError("batch after stop")
        )
        scheduler.inbox.put(
            IncomingMessage(request_id=first.request_id, type="new_request", data=first)
        )
        scheduler.event_loop_normal()
        assert not scheduler.running
    else:
        scheduler.process_input_and_cut_wave_requests([first])
    assert adapter.states[first_id].history_cut_count == int(cut)
    assert scheduler.outbox.empty()
    waiting = [request.rid for request in scheduler.waiting_queue]
    if cut and ranks == 1 and not paused:
        assert scheduler.inbox.empty()
        assert waiting == (
            [first.request_id] if stop else [first.request_id, sibling.request_id]
        )
    else:
        assert waiting == [first.request_id]
        assert scheduler.inbox.get_nowait().data is sibling


def open_hybrid_session(
    adapter: AmphionLiveThinkerAdapter, session_identity: SessionIdentity
) -> AmphionLiveUnitRequestData:
    """Open a hybrid session and build its system_prefix opening unit as the session bridge does."""
    request = OmniRequest(inputs=None, params={"mode": "qa"})
    opening = adapter.open(session_identity, request)
    assert opening is not None
    prefix = adapter.build(
        session_identity, opening, StagePayload(session_identity.id, request, None)
    )
    assert prefix.phase == "system_prefix" and prefix.prefill_plan is None
    return prefix


@pytest.mark.parametrize("model_type", ["qwen3_5_text", "qwen3"])
def test_history_cuts_keep_the_pinned_system_prompt_and_newest_unit_aligned_with_the_session(
    model_type: ModelArchitectureType,
) -> None:
    """Dense and hybrid cuts keep the pinned prompt, newest unit and aligned fusion rows."""
    torch.manual_seed(11)
    adapter = make_frame_adapter(
        SMALL_WINDOW,
        model_type=model_type,
    )
    session_identity = SessionIdentity("pinned-prefix")
    if adapter.spec.is_hybrid_backbone:
        prefix = open_hybrid_session(adapter, session_identity)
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
        unit = build_frame_unit(adapter, session_identity, frame_index, insert_words=20)
        cut = adapter.plan_history_cut(
            session_identity, unit, bridge_history_length(state), DEFAULT_CONTEXT_LENGTH
        )
        if cut is not None:
            assert cut.ranges[0][0] == state.unit_starts[0] == system_length
            newest_unit_rows = state.completed_unit_fusion_rows[-1]
            adapter.on_history_cut(session_identity, cut)
            assert state.completed_unit_fusion_rows[-1] is newest_unit_rows
        else:
            pass
        finish_frame_unit(adapter, session_identity, unit)
        pinned_rows = state.pinned_fusion_rows
        assert pinned_rows is not None and int(pinned_rows.shape[0]) == system_length
        assert state.unit_starts[0] == system_length
        assert (
            state.unit_starts[-1] + len(state.completed_unit_fusion_rows[-1])
            == state.cursor.position_count
        )
        assert torch.equal(
            torch.cat(slice_fusion_suffix(state, 0, state.cursor.position_count)),
            torch.cat([pinned_rows, *state.completed_unit_fusion_rows]),
        )
        frame_index += 1


@pytest.mark.parametrize(
    ("minimum", "alternating", "retained"),
    [(3, False, 65), (300, False, 601), (300, True, 601)],
)
def test_vad_keeps_a_full_speech_run_at_trim(
    minimum: int, alternating: bool, retained: int
) -> None:
    adapter = make_session_adapter()
    identity = SessionIdentity("vad")
    adapter.open(identity, OmniRequest(None, params={"system_ids": [1]}))
    state = adapter.states[identity]
    state.decode_preset = replace(state.decode_preset, min_user_speech_frames=minimum)
    cursor = state.cursor
    cursor.is_idle_paused = True
    for index in range(2 * retained):
        speech = not alternating or index % 2 == 1
        payload = frame_payload(identity, index)
        payload.data.update(is_listening_speech=speech, is_talking_over_speech=speech)
        if index % 4 == 0:
            payload.data["encoder_frame"] = None
        else:
            pass
        adapter.complete_without_generation(identity, frame_chunk(index), payload)
        assert state.user_speech_run(
            index, adapter.spec.user_frame_lag, minimum
        ) == min(index // 2 if alternating else index, minimum)
    assert cursor.block_history_base_index == retained
    assert len(cursor.block_talking_over) == len(cursor.block_listening) == retained
    assert not state.has_vad_block(retained - 1) and state.has_vad_block(retained)


def test_abort_restores_quiet_counter() -> None:
    adapter = make_frame_adapter()
    identity = SessionIdentity("quiet")
    adapter.open(
        identity, OmniRequest(None, params={"system_ids": [1], "idle_pause": True})
    )
    state = adapter.states[identity]
    build_frame_unit(adapter, identity, 0)
    assert state.cursor.quiet_frames_since_reply == 1
    abort_session_unit(adapter, identity)
    assert state.cursor.quiet_frames_since_reply == 0


@pytest.mark.parametrize("finished_before_build", [True, False])
def test_talker_stop_survives_abort(finished_before_build: bool) -> None:
    adapter = make_frame_adapter()
    identity = SessionIdentity("talker-stop")
    adapter.open(identity, OmniRequest(None, params={"system_ids": [1]}))
    state = adapter.states[identity]
    state.cursor.active_reply = ActiveReplyState(
        reply_id=7, start_frame=0, text_finished=finished_before_build
    )
    state.update_talker_speaking(True, reply_id=7)
    build_frame_unit(adapter, identity, 0)
    state.cursor.active_reply.text_finished = True
    state.update_talker_speaking(False, reply_id=7)
    abort_session_unit(adapter, identity)
    assert not state.talker_speaking and state.cursor.active_reply is None


def test_dense_insert_reserves_unprefilled_system_and_first_frame() -> None:
    """An oversized insert used to block every subsequent attempt to build frame zero."""
    adapter = make_frame_adapter(SMALL_WINDOW)
    identity = SessionIdentity("dense")
    adapter.open(identity, OmniRequest(None, params={"system_ids": [1] * 100}))
    state = adapter.states[identity]
    envelope = len(adapter.layout.message_token_ids("user", "word")) - 1
    payload = frame_payload(identity, 0, insert_words=156 - envelope)
    payload.data["encoder_frame"] = None
    with pytest.raises(ValueError, match="limit for one frame"):
        adapter.prepare_unit(identity, frame_chunk(0), payload)
    assert not state.cursor.pending_inserts
    state.cursor.pending_replay_users = [torch.zeros(1, 2, 32)]
    payload.data["insert"]["text"] = " ".join(["word"] * (153 - envelope))
    assert adapter.prepare_unit(identity, frame_chunk(0), payload).bypass_generation
    with pytest.raises(ValueError, match="limit for one frame"):
        adapter.prepare_unit(identity, frame_chunk(0), payload)
    unit = adapter.build(identity, frame_chunk(0), frame_payload(identity, 0))
    assert unit.prefill_plan.expected_new_positions == 256


def test_off_window_allows_large_inserts_and_tool_calls() -> None:
    adapter = make_frame_adapter()
    identity = SessionIdentity("off")
    adapter.open(
        identity,
        OmniRequest(
            None, params={"system_ids": [1], "decode": {"max_tool_tokens": 513}}
        ),
    )
    unit = build_frame_unit(adapter, identity, 0, insert_words=2049)
    assert unit.prefill_plan.expected_new_positions > 2049
    assert unit.max_new_tokens > 513


def test_consecutive_large_inserts_are_refused_before_the_window_overflows() -> None:
    """Two consecutive inserts used to overflow the window even after the deepest cut."""
    adapter = make_frame_adapter(
        AmphionLiveContextWindowConfig(window_high_tokens=4096, window_low_tokens=2560)
    )
    session_identity = SessionIdentity("large-inserts")
    adapter.open(
        session_identity,
        OmniRequest(inputs=None, params={"mode": "qa", "system_ids": [1] * 2048}),
    )
    state = adapter.states[session_identity]
    envelope_tokens = len(adapter.layout.message_token_ids("user", "word")) - 1
    insert_words = 2000 - envelope_tokens
    finish_frame_unit(
        adapter,
        session_identity,
        build_frame_unit(adapter, session_identity, 0, insert_words=insert_words),
    )
    assert state.cursor.position_count == 2048 + 2000 + 1
    positions_before = state.cursor.position_count
    blocks_before = list(state.cursor.block_listening)
    unit_starts_before = list(state.unit_starts)

    with pytest.raises(ValueError, match="limit for one frame"):
        build_frame_unit(adapter, session_identity, 1, insert_words=insert_words)
    assert state.cursor.pending_inserts == []

    queued_insert = adapter.layout.message_token_ids(
        "user", " ".join(["word"] * insert_words)
    )
    state.cursor.pending_inserts = [queued_insert]
    with pytest.raises(ContextExhaustedError, match="high watermark"):
        build_frame_unit(adapter, session_identity, 1)
    assert state.cursor.pending_inserts == [queued_insert]
    assert state.unit_rollback is None
    state.cursor.pending_inserts = []

    unit = build_frame_unit(adapter, session_identity, 1)
    with pytest.raises(ContextExhaustedError, match="history capacity"):
        adapter.plan_history_cut(
            session_identity, unit, bridge_history_length(state), 1024
        )
    assert state.unit_starts == unit_starts_before
    assert state.cursor.position_count == positions_before
    assert state.cursor.block_listening[:-1] == blocks_before


@pytest.mark.parametrize("previous_cuts", [0, 1])
def test_hybrid_lost_kv_fails_alone_at_admission(previous_cuts: int) -> None:
    """Losing KV before the first cut used to abort healthy sessions in the same prefill batch."""
    adapter = make_frame_adapter(SMALL_WINDOW, "qwen3_5_text")
    lost, healthy = SessionIdentity("lost"), SessionIdentity("healthy")
    scheduler = frame_admission_scheduler(adapter, lost, healthy)
    bridge = scheduler.session_bridge
    scheduler.tree_cache.session_records = lambda: {
        lost.id: SimpleNamespace(holds_kv=False, kv_allocated_len=0),
        healthy.id: SimpleNamespace(
            holds_kv=True,
            kv_allocated_len=adapter.states[healthy].cursor.position_count,
        ),
    }
    requests = [
        frame_payload(lost, 2, insert_words=0 if previous_cuts else 100),
        frame_payload(healthy, 2),
    ]
    state = adapter.states[lost]
    state.history_cut_count = previous_cuts
    before = state.cursor.position_count

    scheduler.process_input_requests(requests)

    error = scheduler.outbox.get_nowait()
    assert error.request_id == requests[0].request_id and isinstance(
        error.data, ContextExhaustedError
    )
    assert "lost KV state" in str(error.data) and scheduler.outbox.empty()
    assert scheduler.aborted_request_ids == {requests[0].request_id}
    assert state.history_cut_count == previous_cuts and state.unit_rollback is None
    assert (
        scheduler.session_controller.get(lost.id).committed_origin_len
        == state.cursor.position_count
        == before
    )
    assert bridge.sessions[lost.id].unit is None
    [accepted] = scheduler.waiting_queue
    assert accepted.rid == requests[1].request_id
    assert accepted.omni_data.session_history_length == bridge_history_length(
        adapter.states[healthy]
    )
    finish_frame_unit(adapter, healthy, accepted.omni_data)
    assert len(adapter.states[healthy].unit_starts) == 3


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
    """A retry must omit the aborted frame from replay and preserve any completed cut."""
    window = AmphionLiveContextWindowConfig(
        sliding_window_mode="basic" if is_after_cut else "off",
        window_high_tokens=256,
        window_low_tokens=128,
    )
    torch.manual_seed(3)
    reference = make_frame_adapter(window)
    torch.manual_seed(3)
    aborted = make_frame_adapter(window)
    pair = (reference, aborted)
    session_identity = SessionIdentity("rollback")
    for adapter in pair:
        adapter.open(session_identity, OmniRequest(inputs=None, params={"mode": "qa"}))
    for frame_index in range(64):
        units = [
            build_frame_unit(adapter, session_identity, frame_index, insert_words=30)
            for adapter in pair
        ]
        cuts = [
            adapter.plan_history_cut(
                session_identity,
                unit,
                bridge_history_length(adapter.states[session_identity]),
                DEFAULT_CONTEXT_LENGTH,
            )
            for adapter, unit in zip(pair, units)
        ]
        assert cuts[0] == cuts[1]
        if cuts[0] is not None or (frame_index == 3 and not is_after_cut):
            break
        else:
            for adapter, unit in zip(pair, units):
                finish_frame_unit(adapter, session_identity, unit)
    [cut, _] = cuts
    state = aborted.states[session_identity]
    positions_before = state.cursor.position_count
    for adapter, unit in zip(pair, units):
        if cut is not None:
            adapter.on_history_cut(session_identity, cut)
        else:
            pass
        prefill_units(adapter, [unit])

    abort_session_unit(aborted, session_identity)
    retried_unit = build_frame_unit(aborted, session_identity, frame_index)

    assert (cut is not None) == is_after_cut
    assert state.cursor.position_count == positions_before - (
        0 if cut is None else cut.length
    )
    assert state.history_cut_count == int(is_after_cut)
    assert (
        aborted.plan_history_cut(
            session_identity,
            retried_unit,
            bridge_history_length(state),
            DEFAULT_CONTEXT_LENGTH,
        )
        is None
    )
    finish_frame_unit(aborted, session_identity, retried_unit)
    reference.result(session_identity, units[0])
    expected = reference.states[session_identity]
    assert state.cursor.position_count == expected.cursor.position_count
    assert state.unit_starts == expected.unit_starts
    assert state.cursor.block_listening == expected.cursor.block_listening
    assert [(frame, closed) for frame, _, closed in state.cursor.recent_users] == [
        (frame, closed) for frame, _, closed in expected.cursor.recent_users
    ]
    assert all(
        torch.equal(user, expected_user)
        for (_, user, _), (_, expected_user, _) in zip(
            state.cursor.recent_users, expected.cursor.recent_users
        )
    )
    assert torch.equal(state.cursor.fusion_history, expected.cursor.fusion_history)
    assert torch.equal(
        torch.cat(slice_fusion_suffix(state, 0, state.cursor.position_count)),
        torch.cat(slice_fusion_suffix(expected, 0, expected.cursor.position_count)),
    )


def test_unit_aborted_mid_reply_header_restores_the_reply_and_header_state() -> None:
    """An abort while a reply header decoded left the header open and the reply grown, so the retried frame continued tokens the session never kept."""
    adapter = make_frame_adapter()
    session_identity = SessionIdentity("rollback-mid-header")
    adapter.open(session_identity, OmniRequest(inputs=None, params={"mode": "qa"}))
    state = adapter.states[session_identity]
    finish_frame_unit(
        adapter, session_identity, build_frame_unit(adapter, session_identity, 0)
    )
    state.cursor.active_reply = ActiveReplyState(
        reply_id=1, start_frame=0, token_ids=[30]
    )
    state.cursor.recent_yield_probs = [0.1]
    build_frame_unit(adapter, session_identity, 1)
    header_state = (
        state.cursor.in_header,
        state.cursor.is_open,
        state.cursor.yield_pending,
        state.cursor.prev_token_id,
        state.cursor.reply_counter,
        list(state.cursor.recent_yield_probs),
    )
    assert state.cursor.active_reply is not None
    state.cursor.active_reply.token_ids.append(31)
    state.cursor.in_header = state.cursor.is_open = state.cursor.yield_pending = True
    state.cursor.prev_token_id = adapter.spec.im_start_token_id
    state.cursor.reply_counter += 1
    state.cursor.recent_yield_probs.append(0.9)
    state.cursor.yielded_reply_ids.append(1)

    abort_session_unit(adapter, session_identity)

    assert state.cursor.active_reply == ActiveReplyState(
        reply_id=1, start_frame=0, token_ids=[30]
    )
    assert header_state == (
        state.cursor.in_header,
        state.cursor.is_open,
        state.cursor.yield_pending,
        state.cursor.prev_token_id,
        state.cursor.reply_counter,
        state.cursor.recent_yield_probs,
    )
    assert list(state.cursor.yielded_reply_ids) == []


def test_a_failed_hybrid_opening_closes_the_session_once_and_reopens_clean() -> None:
    """A failed hybrid opening unit closes its session exactly once and drops its state, so a fresh open of the same session id starts clean."""
    adapter = make_frame_adapter(WINDOW_OFF, model_type="qwen3_5_text")
    scheduler = ar_session_scheduler()
    scheduler.max_running_requests = 4
    scheduler.session_controller.open.return_value = SimpleNamespace(success=True)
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

    scheduler.enqueue_built_request(opening, False, opening_data)

    assert scheduler.outbox.get_nowait().data is error and scheduler.outbox.empty()
    assert not bridge.units_by_request_id and not bridge.sessions
    assert session_identity not in adapter.states
    scheduler.session_controller.close.assert_called_once()
    reopened_identity = replace(session_identity, open_index=2)
    reopen_operation = SessionOperation("open", reopened_identity, ("thinker",))
    assert (
        bridge.apply_operation(StagePayload("reopen", request, None), reopen_operation)
        == []
    )
    assert adapter.states[reopened_identity].cursor.position_count == 0
    assert list(bridge.units_by_request_id) == ["reopen"]


def test_fusion_suffix_matches_the_full_history_tail_for_every_split() -> None:
    """The suffix fed to prefill is exactly the tail of the pinned, completed and in-flight rows for every cached and uncached split."""
    full_history = torch.randn(15, 4, generator=torch.Generator().manual_seed(0))
    pinned_rows, *unit_rows = torch.split(full_history, [3, 5, 1, 2, 2, 1, 1])
    state = AmphionLiveSessionState(
        mode="qa",
        decode_preset=make_test_spec().decode_preset,
        system_ids=[1, 2, 3],
        cursor=TurnCursorState(prev_token_id=0, position_count=15),
        pinned_fusion_rows=pinned_rows,
        completed_unit_fusion_rows=unit_rows[:3],
        in_flight_fusion_rows=unit_rows[3:],
    )

    for cached_positions in range(state.cursor.position_count):
        uncached_positions = state.cursor.position_count - cached_positions
        assert torch.equal(
            torch.cat(slice_fusion_suffix(state, cached_positions, uncached_positions)),
            full_history[cached_positions:],
        )
    with pytest.raises(RuntimeError, match="not aligned"):
        slice_fusion_suffix(state, 0, state.cursor.position_count + 1)


def start_header_continuation(
    adapter: AmphionLiveThinkerAdapter,
    identity: SessionIdentity,
    frame_index: int,
    *,
    decode_steps: int = 4,
) -> AmphionLiveUnitRequestData:
    unit = build_frame_unit(adapter, identity, frame_index)
    prefill_units(adapter, [unit])
    state = adapter.states[identity]
    runner = make_frame_runner(adapter)
    runner.header_tail = [20, 21, 22]
    runner.step_frame_phase(unit, state, adapter.spec.im_start_token_id, 0.0)
    assert adapter.early_result(identity, unit) is not None
    for _ in range(decode_steps):
        runner.before_decode(Mock(), Mock(), [SchedulerRequest(identity.id, data=unit)])
        decoded = runner.model.set_decode_input_embeds.call_args.args[0]
        assert torch.equal(state.in_flight_fusion_rows[-1], decoded)
        if unit.phase == "header_burst":
            runner.step_header_burst_phase(unit, state)
        else:
            logits = torch.zeros(adapter.spec.vocab_size)
            logits[adapter.spec.im_end_token_id] = 1
            runner.step_decision_word_phase(unit, state, logits)
    return unit


def test_header_continuation_commits_and_cuts_as_one_unit() -> None:
    """The early answer must leave the frame open until all four header steps commit with it."""
    adapter = make_frame_adapter(SMALL_WINDOW)
    identity = SessionIdentity("continuation-cut")
    adapter.open(identity, OmniRequest(None, params={"system_ids": [1]}))
    state = adapter.states[identity]
    finish_frame_unit(adapter, identity, build_frame_unit(adapter, identity, 0))
    unit = start_header_continuation(adapter, identity, 1)
    assert unit.is_unit_done
    assert state.unit_starts == [1] and state.unit_rollback is not None
    adapter.finish_continuation(unit)
    assert state.unit_rollback is None and not state.in_flight_fusion_rows
    assert state.unit_starts == [1, 2] and state.cursor.position_count == 7
    assert len(state.completed_unit_fusion_rows[-1]) == 5

    finish_frame_unit(
        adapter, identity, build_frame_unit(adapter, identity, 2, insert_words=140)
    )
    newest = state.completed_unit_fusion_rows[-1]
    next_unit = build_frame_unit(adapter, identity, 3, insert_words=108)
    cut = adapter.plan_history_cut(
        identity, next_unit, bridge_history_length(state), DEFAULT_CONTEXT_LENGTH
    )
    assert cut is not None and cut.ranges == ((1, 7),)
    adapter.on_history_cut(identity, cut)
    assert state.unit_starts == [1] and state.completed_unit_fusion_rows[0] is newest
    finish_frame_unit(adapter, identity, next_unit)
    assert torch.equal(
        torch.cat(slice_fusion_suffix(state, 1, state.cursor.position_count - 1)),
        torch.cat(state.completed_unit_fusion_rows),
    )


def test_aborts_around_a_header_continuation_roll_back_the_unit_and_keep_one_opening() -> (
    None
):
    """An abort rolls back the full frame and preserves only an undelivered opening."""
    adapter = make_frame_adapter()
    session_identity = SessionIdentity("continuation-abort")
    adapter.open(session_identity, OmniRequest(inputs=None, params={"mode": "qa"}))
    state = adapter.states[session_identity]
    finish_frame_unit(
        adapter, session_identity, build_frame_unit(adapter, session_identity, 0)
    )
    positions_before = state.cursor.position_count
    unit_starts_before = list(state.unit_starts)
    start_header_continuation(adapter, session_identity, 1, decode_steps=2)

    abort_session_unit(adapter, session_identity)

    assert state.cursor.position_count == positions_before
    assert state.unit_starts == unit_starts_before
    assert not state.in_flight_fusion_rows and state.unit_rollback is None
    adapter.finish_continuation(start_header_continuation(adapter, session_identity, 1))
    opening = state.cursor.deferred_opening
    assert opening is not None
    prefill_units(adapter, [build_frame_unit(adapter, session_identity, 2)])
    abort_session_unit(adapter, session_identity)
    assert state.cursor.deferred_opening is opening
    start_header_continuation(adapter, session_identity, 2, decode_steps=0)
    assert state.cursor.deferred_opening is None
    abort_session_unit(adapter, session_identity)
    assert state.cursor.deferred_opening is None
