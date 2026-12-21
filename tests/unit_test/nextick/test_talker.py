# SPDX-License-Identifier: Apache-2.0
"""NexTick speech stage contract, coalescing, checkpoint and decoding tests."""

from __future__ import annotations

import asyncio
import inspect
import json
import queue
import threading
import time
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import Literal
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import (
    LlamaConfig,
    LlamaModel,
    PreTrainedTokenizerFast,
    Qwen3ASREncoder,
    Qwen3ASREncoderConfig,
    WhisperFeatureExtractor,
)

from sglang_omni.client.client import Client
from sglang_omni.config.manager import ConfigManager
from sglang_omni.config.placement import build_stage_placement_plan
from sglang_omni.config.topology import (
    build_process_topology_plan,
    compile_logical_processes,
)
from sglang_omni.models.minicpm_o.components.token2wav.vocoder import (
    StreamCaches,
    StreamChunk,
)
from sglang_omni.models.minicpm_o.components.tts_runtime import (
    CODEC_CHUNK_SIZE,
    MiniCPMOVocoderRuntime,
    SynthesisRequest,
)
from sglang_omni.models.minicpm_o.native_config import MiniCPMODuplexPipelineConfig
from sglang_omni.models.minicpm_o.native_stages import (
    SpeechHooks,
    create_speech_scheduler,
    vocoder_runs_unit,
)
from sglang_omni.models.nextick.bundle import NexTickBundle
from sglang_omni.models.nextick.config import (
    EntryClass,
    NexTickPipelineConfig,
    NexTickSpeechPipelineConfig,
    NexTickTalkerSettings,
    Variants,
)
from sglang_omni.models.nextick.lazy_aut import LazyAuTEncoder
from sglang_omni.models.nextick.realtime import (
    NexTickOutput,
    NexTickVoiceOutput,
    deployment,
)
from sglang_omni.models.nextick.session_adapter import (
    NexTickDecisionRequestData,
    NexTickStep,
    NexTickThinkerAdapter,
)
from sglang_omni.models.nextick.talker_graph import (
    PAGE_SIZE,
    BatchedTalkerPool,
    BatchedUnitRequest,
    PagedKVTable,
    StaticTalkerCache,
)
from sglang_omni.models.nextick.talker_spec import (
    NexTickTalkerSpec,
    attach_talker_to_bundle,
)
from sglang_omni.models.nextick.talker_stage import (
    NexTickTalkerHooks,
    SpeechUnit,
    TalkerDecoder,
    TalkerSessionState,
    TurnState,
    create_talker_scheduler,
    silent_unit,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import (
    SESSION_METADATA_KEY,
    OutputChunk,
    ResourceUsage,
    SessionIdentity,
    SessionOperation,
    TimedChunk,
)
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.session import (
    SessionAppend,
    SessionContext,
    SessionScheduler,
)
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    AudioFinished,
    OutputEvent,
    ResponseFinished,
    ResponseStarted,
    TextDelta,
    TextFinished,
)
from tests.unit_test.fixtures.accelerator import require_cuda

TOOL_START, TOOL_END = 151_657, 151_658
PAD, TURN_EOS, CHUNK_EOS, WINDOW = 151_665, 151_666, 151_668, 151_669
HEL, LO, WORLD, COMMA, YES, FIRST_BYTE, OTHER_BYTES, HAN, DOT = range(9)
LOUD_FRAME = np.full(1280, 4096, dtype="<i2").tobytes()
QUIET_FRAME = bytes(len(LOUD_FRAME))
POOL_DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.accelerator)]
IDENTITY = SessionIdentity("voice-test")
SPEECH_KEYS = {
    "text",
    "codec_tokens",
    "speech_turn_start",
    "end_of_turn",
    "ends_previous_turn",
    "is_listen",
    "is_speech_cut",
    "delegates",
    "talker_conditions",
}


@pytest.fixture(scope="module")
def tokenizer() -> PreTrainedTokenizerFast:
    # Real byte-level decoding reproduces the replacement character on a partial BPE split.
    byte_level = pre_tokenizers.ByteLevel(add_prefix_space=False)
    han = byte_level.pre_tokenize_str("你")[0][0]
    pieces = ["Hel", "lo", "Ġworld", ",", "Yes", han[:1], han[1:], han, "."]
    backend = Tokenizer(models.BPE({piece: i for i, piece in enumerate(pieces)}, []))
    backend.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(tokenizer_object=backend)


@pytest.fixture(scope="module")
def bundle(
    tmp_path_factory: pytest.TempPathFactory, tokenizer: PreTrainedTokenizerFast
) -> NexTickBundle:
    directory = tmp_path_factory.mktemp("nextick")
    metadata = {
        "token_ids": dict(
            chunk_eos=CHUNK_EOS,
            turn_eos=TURN_EOS,
            pad=PAD,
            tool_call_start=TOOL_START,
            tool_call_end=TOOL_END,
            window=[WINDOW],
        ),
        "window_ms": [320],
        "window_readout_position": "pre_eos",
        "decoding": dict(
            merge_eos_write=True,
            chunk_eos_threshold=0.5,
            speak_window_decisions=1,
            max_tokens_per_chunk=8,
            max_tool_call_tokens=64,
        ),
        "schedule": dict(
            early_wake=True,
            offset_wake_frames=0,
            onset_drop=False,
            min_window_ms=320,
            delay_budget_ms=0,
            vad_frame_seconds=0.08,
            vad_dbfs=-40,
            vad_frames=2,
        ),
        "prompt_ids": {"aqa": [1]},
    }
    (directory / "nextick.json").write_text(json.dumps(metadata))
    save_file(
        {"allowed_tokens": torch.ones(152064, dtype=torch.bool)},
        directory / "allowed_tokens.safetensors",
    )
    tokenizer.save_pretrained(directory / "llm")
    return NexTickBundle.load(directory)


@pytest.fixture(scope="module")
def spec() -> NexTickTalkerSpec:
    return NexTickTalkerSpec(
        user_audio_mode="none",
        condition_dim=16,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        num_audio_tokens=24,
        audio_eos_id=23,
        max_codes_per_unit=5,
        max_codes_final_unit=12,
        repetition_window=4,
    )


@pytest.fixture(scope="module")
def weights(tmp_path_factory: pytest.TempPathFactory, spec: NexTickTalkerSpec) -> Path:
    path = tmp_path_factory.mktemp("weights") / "source.safetensors"
    return write_weights(path, spec)


def write_weights(path: Path, spec: NexTickTalkerSpec) -> Path:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        width = spec.hidden_size
        model = LlamaModel(
            LlamaConfig(
                vocab_size=16,
                hidden_size=width,
                num_hidden_layers=spec.num_hidden_layers,
                num_attention_heads=spec.num_attention_heads,
                num_key_value_heads=spec.num_key_value_heads,
                intermediate_size=spec.intermediate_size,
            )
        )
        tensors = {
            **{
                f"tts.model.{name}": tensor
                for name, tensor in model.state_dict().items()
            },
            "tts.emb_text.weight": torch.randn(spec.num_text_tokens, width),
            "tts.emb_code.0.weight": torch.randn(24, width),
            "tts.head_code.0.parametrizations.weight.original0": torch.rand(24, 1),
            "tts.head_code.0.parametrizations.weight.original1": torch.randn(24, width),
            "tts.projector_semantic.linear1.weight": torch.randn(
                width, spec.condition_dim
            ),
            "tts.projector_semantic.linear1.bias": torch.zeros(width),
            "tts.projector_semantic.linear2.weight": torch.randn(width, width),
            "tts.projector_semantic.linear2.bias": torch.zeros(width),
            "tts.projector_spk.linear1.weight": torch.zeros(1),
            "other": torch.zeros(1),
        }
        save_file(tensors, path, metadata={"condition": "user_audio"})
    return path


@pytest.fixture(scope="module")
def decoder(spec: NexTickTalkerSpec, weights: Path) -> TalkerDecoder:
    return TalkerDecoder(spec, weights, device="cpu", dtype=torch.float32)


@pytest.fixture
def hooks(
    decoder: TalkerDecoder, bundle: NexTickBundle, tokenizer: PreTrainedTokenizerFast
) -> NexTickTalkerHooks:
    return NexTickTalkerHooks(
        decoder,
        bundle,
        tokenizer,
        settings=NexTickTalkerSettings(first_unit_min_tokens=2),
    )


def decision(*ids: int, seconds: float = 0.16) -> dict[str, object]:
    return dict(
        is_decision=True,
        token_ids=list(ids),
        decision_end_seconds=seconds,
        end_of_turn=TURN_EOS in ids,
    )


def session_append(
    record: dict[str, object],
    *,
    pcm: bytes = b"\x00\x00",
    eos: bool = False,
    identity: SessionIdentity = IDENTITY,
) -> SessionAppend:
    return SessionAppend(
        chunk=TimedChunk("audio", 0, len(pcm) / 32, 0, pcm, format="pcm16", eos=eos),
        payload=StagePayload("unit", OmniRequest(None), record),
        context=SessionContext(
            session_identity=identity, cancelled=threading.Event(), emit=Mock()
        ),
    )


def test_attach_talker_and_create_scheduler(
    tmp_path: Path,
    bundle: NexTickBundle,
    spec: NexTickTalkerSpec,
    weights: Path,
) -> None:
    source = tmp_path / "minicpm"
    assets = source / "assets"
    (assets / "token2wav").mkdir(parents=True)
    (assets / spec.prompt_wav).write_bytes(b"prompt")
    tts = {
        name: getattr(spec, name)
        for name in (
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "max_position_embeddings",
            "num_audio_tokens",
            "num_text_tokens",
            "normalize_projected_hidden",
        )
    }
    tts["audio_bos_token_id"] = spec.audio_bos_id
    (source / "config.json").write_text(json.dumps({"tts_config": tts}))
    config = source / "train.yaml"
    config.write_text(
        "talker:\n  condition: user_audio\n  user_audio_seconds: 2\n  max_codes_per_unit: 5\n  max_codes_final_unit: 12\n"
    )
    directory = bundle.llm_dir.parent
    built = attach_talker_to_bundle(
        directory,
        weights,
        source,
        config,
        aut_path=tmp_path / "asr",
        symlink_weights=True,
    )
    assert NexTickTalkerSpec.load(directory) == built
    assert built.condition_dim == 16 and built.user_audio_chunks == 2
    assert built.aut_path == str(tmp_path / "asr")
    assert (directory / built.weights).samefile(weights)
    assert (directory / "assets" / "token2wav").samefile(assets / "token2wav")
    assert (directory / "assets" / "HT_ref_audio.wav").read_bytes() == b"prompt"
    manager = ConfigManager(
        NexTickSpeechPipelineConfig(model_path=str(directory), max_sessions=96)
    )
    pipeline = manager.merge_config(
        manager.parse_extra_args(
            [
                "--talker.user_audio_mode",
                "off",
                "--talker.max_turn_positions",
                "256",
                "--talker.gather_window_ms",
                "13",
                "--talker.dtype",
                "float32",
            ]
        )
    )
    with patch("sglang_omni.models.nextick.talker_stage.LazyAuTEncoder") as encoder:
        scheduler = create_talker_scheduler(
            str(directory), device="cpu", **pipeline.stage_factory_kwargs("talker")
        )
        encoder.assert_not_called()
    assert type(scheduler) is SessionScheduler
    assert scheduler.max_batch_size == 96
    assert scheduler.gather_window_seconds == pytest.approx(0.013)
    assert scheduler.session_hooks.settings.user_audio_mode == "none"
    assert scheduler.session_hooks.pool.max_slots == 48
    assert scheduler.session_hooks.pool.length == 256
    attach_talker_to_bundle(directory, weights, source, config, user_audio_mode="none")
    assert not (directory / built.weights).is_symlink()
    with patch("sglang_omni.models.nextick.talker_stage.LazyAuTEncoder") as encoder:
        scheduler = create_talker_scheduler(
            str(directory),
            device="cpu",
            dtype="float32",
            max_active_turns=2,
            turn_silence_timeout_seconds=1.6,
            barge_in_silence_seconds=0.64,
        )
        encoder.assert_not_called()
    hooks = scheduler.session_hooks
    assert hooks.pool.max_slots == 2 and not hooks.free_caches
    assert hooks.settings.turn_silence_timeout_seconds == 1.6
    assert hooks.settings.barge_in_silence_seconds == 0.64
    hooks.open(IDENTITY, OmniRequest(None))
    result = hooks.append_batch([session_append(decision(YES, TURN_EOS))])[0].data
    assert result["text"] == "Yes" and result["end_of_turn"]
    assert hooks.usage(IDENTITY).bytes == 0
    hooks.close(IDENTITY)
    config.write_text("talker:\n  condition: thinker_hidden\n")
    with pytest.raises(ValueError, match="condition"):
        attach_talker_to_bundle(directory, weights, source, config)
    assert NexTickTalkerSpec.load(directory).user_audio_mode == "none"


def test_spec_rejects_bad_condition_and_sampling(spec: NexTickTalkerSpec) -> None:
    with pytest.raises(ValueError, match="audio_eos_id"):
        replace(spec, audio_eos_id=0).validate()
    with pytest.raises(ValueError, match="temperature"):
        replace(spec, temperature=0).validate()
    with pytest.raises(ValueError, match="user_audio_chunks"):
        replace(spec, user_audio_mode="aut", user_audio_chunks=0).validate()


def test_weight_norm_and_prefix(decoder: TalkerDecoder, weights: Path) -> None:
    tensors = load_file(weights)
    magnitude = tensors["tts.head_code.0.parametrizations.weight.original0"]
    direction = tensors["tts.head_code.0.parametrizations.weight.original1"]
    torch.testing.assert_close(
        decoder.head_code.weight, magnitude * torch.nn.functional.normalize(direction)
    )
    torch.testing.assert_close(decoder.emb_text.weight, tensors["tts.emb_text.weight"])
    torch.testing.assert_close(
        decoder.projector.linear1.weight,
        tensors["tts.projector_semantic.linear1.weight"],
    )
    prefix = decoder.user_audio_prefix(torch.ones(5, 16))
    torch.testing.assert_close((prefix - decoder.audio_slot).norm(dim=1), torch.ones(5))


@pytest.mark.parametrize("max_codes", [0, 3, 21])
def test_static_cache_greedy_parity(decoder: TalkerDecoder, max_codes: int) -> None:
    cache = StaticTalkerCache(decoder, graph=False, greedy=True, block=4)
    for _ in range(2):
        eager, static = TurnState(), TurnState(cache=cache)
        for ids in ([HEL, LO, COMMA], [WORLD, DOT]):
            inputs = torch.cat((decoder.text_conditions(ids), decoder.audio_bos[None]))
            expected = decoder.generate_unit(
                inputs, eager, max_codes=max_codes, greedy=True
            )
            actual = decoder.generate_unit(inputs, static, max_codes=max_codes)
            assert actual == expected and len(actual) <= max_codes
            assert all(0 <= code < decoder.spec.audio_eos_id for code in actual)
            assert static.position == eager.position == eager.past.get_seq_length()
    with pytest.raises(ValueError, match="positions"):
        cache.generate_unit(inputs, cache.length - 1, max_codes=2)


@pytest.mark.accelerator
def test_cuda_graph_greedy_parity(spec: NexTickTalkerSpec, weights: Path) -> None:
    require_cuda()
    decoder = TalkerDecoder(spec, weights, device="cuda", dtype=torch.float32)
    graph = StaticTalkerCache(decoder, graph=True, greedy=True)
    graph.warm_up()
    eager = StaticTalkerCache(decoder, graph=False, greedy=True)
    inputs = decoder.text_conditions([HEL, LO, COMMA])
    for start in (0, 250):
        assert graph.generate_unit(inputs, start, max_codes=25) == eager.generate_unit(
            inputs, start, max_codes=25
        )
    assert graph.graphs


@torch.inference_mode()
def test_static_attention_matches_llama_across_buckets(decoder: TalkerDecoder) -> None:
    cache = StaticTalkerCache(decoder, graph=False)
    inputs = torch.cat(
        (
            decoder.text_conditions([HEL, LO] * 127),
            decoder.audio_bos[None],
            decoder.emb_code(torch.tensor([2, 3, 5])),
        )
    )
    reference = decoder.model(
        inputs_embeds=inputs[None], use_cache=False
    ).last_hidden_state
    outputs: list[torch.Tensor] = []
    for start, end in [(0, 255), (255, 256), (256, 257), (257, 258)]:
        positions = torch.arange(start, end)
        mask = (cache.positions[None, : cache.bucket(end)] <= positions[:, None])[
            None, None
        ]
        outputs.append(cache.forward(inputs[None, start:end], positions, mask))
    torch.testing.assert_close(
        torch.cat(outputs, dim=1), reference, atol=1e-5, rtol=1e-5
    )


@pytest.mark.parametrize("device", POOL_DEVICES)
def test_pooled_greedy_matches_dynamic_cache_across_units(
    spec: NexTickTalkerSpec, weights: Path, device: str
) -> None:
    if device == "cuda":
        require_cuda()
    else:
        pass
    decoder = TalkerDecoder(spec, weights, device=device, dtype=torch.float32)
    pool = BatchedTalkerPool(
        decoder,
        max_slots=5,
        greedy=True,
        graph=True,
        block=4,
        graph_batch_sizes=(1, 2, 4),
    )
    pool.warm_up()
    assert not pool.use_flashinfer
    if device == "cuda":
        assert set(pool.graphs) == {
            (width, length) for width in (1, 2, 4) for length in (256, 512)
        }
    else:
        assert not pool.use_graph
    assert [pool.acquire_slot() for _ in range(5)] == list(range(5))
    assert pool.acquire_slot() is None
    turns = [TurnState() for _ in range(5)]
    # The first batch splits at width four. The second reorders three slots in a padded graph.
    for batch in (
        [(3, 1, 0), (0, 9, 3), (1, 3, 15), (4, 19, 9), (2, 255, 4)],
        [(2, 2, 8), (3, 5, 1), (0, 1, 7)],
        [(1, 3, 6), (0, 3, 4)],
    ):
        items = [
            BatchedUnitRequest(
                slot,
                decoder.text_conditions(list(range(size))),
                turns[slot].position,
                cap,
            )
            for slot, size, cap in batch
        ]
        expected = [
            decoder.generate_unit(
                item.inputs, turns[item.slot], max_codes=item.max_codes, greedy=True
            )
            for item in items
        ]
        assert pool.generate_batch(items) == expected
        for slot, turn in enumerate(turns):
            assert turn.position == turn.past.get_seq_length()
            for index, layer in enumerate(turn.past.layers):
                for cache, reference in (
                    (pool.keys, layer.keys),
                    (pool.values, layer.values),
                ):
                    tol = 2e-4 if device == "cuda" else 1e-5
                    torch.testing.assert_close(
                        cache[index, slot, :, : turn.position],
                        reference[0],
                        atol=tol,
                        rtol=3e-3 if device == "cuda" else 1e-5,
                    )
                    assert not cache[index, slot, :, turn.position :].count_nonzero()


def test_paged_table_preserves_slot_order_and_exact_page_boundaries() -> None:
    table = PagedKVTable(width=4, slots=5, pages_per_slot=3)
    slots = torch.arange(5 * 3 * PAGE_SIZE).reshape(5, -1)
    pages = slots.view(-1, PAGE_SIZE)
    for rows in ([(2, 17), (0, 16), (3, 48), (4, 1)], [(1, 32), (4, 1)]):
        indptr, indices, last = table.update(rows)
        assert indptr.dtype == indices.dtype == last.dtype == torch.int32
        assert len(indptr) == len(rows) + 1 and len(indices) == indptr[-1]
        for i, (slot, length) in enumerate(rows):
            visible = pages[indices[indptr[i] : indptr[i + 1]]]
            tokens = torch.cat((visible[:-1].flatten(), visible[-1, : last[i]]))
            assert torch.equal(tokens, slots[slot, :length])


@pytest.mark.accelerator
@pytest.mark.parametrize("kv_heads", [1, 2])
@torch.inference_mode()
def test_flashinfer_bf16_ragged_turns_match_dynamic_cache(
    tmp_path: Path,
    spec: NexTickTalkerSpec,
    bundle: NexTickBundle,
    tokenizer: PreTrainedTokenizerFast,
    kv_heads: int,
) -> None:
    require_cuda()
    if not torch.cuda.is_bf16_supported():
        pytest.skip("Requires BF16 support")
    else:
        pass
    spec = replace(
        spec,
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=2,
        num_key_value_heads=kv_heads,
        num_text_tokens=64,
        shared_text_vocab=32,
        audio_bos_id=60,
        audio_slot_id=61,
        turn_eos_id=62,
    )
    weights = write_weights(tmp_path / "bf16.safetensors", spec)
    decoder = TalkerDecoder(spec, weights, device="cuda", dtype=torch.bfloat16)
    pool = BatchedTalkerPool(decoder, max_slots=4, greedy=True, graph=True)
    assert pool.use_flashinfer and pool.fused is not None
    assert not hasattr(pool, "keys") and not hasattr(pool, "values")
    pool.warm_up()
    assert set(pool.graphs) == {1, 2, 4}
    hooks = NexTickTalkerHooks(
        decoder,
        bundle,
        tokenizer,
        pool=pool,
        settings=NexTickTalkerSettings(unit_min_tokens=1),
    )
    a, b, c = [SessionIdentity(name) for name in ("a", "b", "c")]
    for identity in (a, b, c):
        hooks.open(identity, OmniRequest(None))
    references: dict[SessionIdentity, TurnState] = {}
    # Cross page boundaries, change row order, end one turn and reuse its slot in a padded graph.
    batches = [
        [(a, [YES]), (b, [HAN] * 15), (c, [HEL, LO, COMMA])],
        [(b, [WORLD, DOT]), (a, [TURN_EOS])],
        [(c, [WORLD] * 17), (a, [HAN, HAN]), (b, [DOT, TURN_EOS])],
        [(a, [TURN_EOS])],
        [(c, [TURN_EOS])],
    ]
    for batch in batches:
        appends = [
            session_append(decision(*ids), identity=identity) for identity, ids in batch
        ]
        outputs = hooks.append_batch(appends)
        for (identity, ids), output in zip(batch, outputs, strict=True):
            data = output.data
            final = ids[-1] == TURN_EOS
            assert data["end_of_turn"] is final
            assert data["speech_turn_start"] is (identity not in references)
            turn = references.setdefault(identity, TurnState())
            inputs = torch.cat(
                (
                    decoder.text_conditions(data["talker_conditions"]),
                    decoder.audio_bos[None],
                )
            )
            cap = spec.max_codes_final_unit if final else spec.max_codes_per_unit
            expected = decoder.generate_unit(inputs, turn, max_codes=cap, greedy=True)
            assert data["codec_tokens"] == expected
            live = hooks.states[identity].turn
            if final:
                assert live is None
                references.pop(identity)
                continue
            else:
                assert (
                    live is not None
                    and live.slot is not None
                    and live.position == turn.position
                )
            start = live.slot * pool.fused.pages_per_slot
            for cache, layer in zip(pool.fused.kv_cache, turn.past.layers, strict=True):
                pages = cache[start : start + pool.fused.pages_per_slot]
                assert pages.shape[2] == PAGE_SIZE
                for index, reference in enumerate((layer.keys, layer.values)):
                    actual = (
                        pages[:, index].flatten(0, 1)[: live.position].transpose(0, 1)
                    )
                    torch.testing.assert_close(
                        actual, reference[0], atol=0.015, rtol=0.05
                    )
    assert sorted(pool.free_slots) == list(range(4))


@pytest.mark.parametrize("device", POOL_DEVICES)
@torch.inference_mode()
def test_eos_and_code_caps_redirect_writes_inside_a_block(
    spec: NexTickTalkerSpec, weights: Path, device: str
) -> None:
    if device == "cuda":
        require_cuda()
    else:
        pass
    decoder = TalkerDecoder(spec, weights, device=device, dtype=torch.float32)
    # Three orthogonal inputs make the head emit 0 then EOS, repeat 1, or emit EOS immediately.
    axes = torch.eye(spec.hidden_size, device=device)[:3] * 100
    decoder.head_code.weight.zero_()
    decoder.head_code.weight[0, 0] = 1
    decoder.head_code.weight[1, 1] = 1
    decoder.head_code.weight[spec.audio_eos_id, 2] = 1
    decoder.emb_code.weight[0].copy_(axes[2])
    decoder.emb_code.weight[1].copy_(axes[1])
    decoder.emb_code.weight[spec.audio_eos_id].copy_(axes[1])
    pool = BatchedTalkerPool(
        decoder, max_slots=4, max_positions=256, block=8, graph=True, greedy=True
    )
    items = [
        BatchedUnitRequest(2, axes[0:1], 0, 21),
        BatchedUnitRequest(1, axes[1:2], 0, 10),
        BatchedUnitRequest(3, axes[2:3], 0, 10),
        BatchedUnitRequest(0, axes[1:2], 0, 2),
    ]
    expected = [
        decoder.generate_unit(
            item.inputs, TurnState(), max_codes=item.max_codes, greedy=True
        )
        for item in items
    ]
    assert expected == [[0], [1] * 10, [], [1, 1]]
    assert pool.generate_batch(items) == expected
    assert not pool.states[4].active.any()
    for item, codes in zip(items, expected, strict=True):
        end = len(item.inputs) + len(codes)
        for cache in (pool.keys, pool.values):
            assert cache[:, item.slot, :, end - 1].count_nonzero()
            assert not cache[:, item.slot, :, end:].count_nonzero()
    # Reusing this graph with a padded batch must leave the unselected live slot untouched.
    saved = pool.keys[:, 0].clone(), pool.values[:, 0].clone()
    assert pool.generate_batch(items[:3]) == expected[:3]
    assert torch.equal(pool.keys[:, 0], saved[0]) and torch.equal(
        pool.values[:, 0], saved[1]
    )


def test_pool_rejects_aliases_and_out_of_range_positions(
    decoder: TalkerDecoder,
) -> None:
    pool = BatchedTalkerPool(decoder, max_slots=2, max_positions=256, greedy=True)
    item = BatchedUnitRequest(0, decoder.audio_bos[None], 255, 0)
    assert pool.generate_batch([]) == []
    assert pool.generate_batch([item]) == [[]]
    with pytest.raises(ValueError, match="distinct"):
        pool.generate_batch([item, item])
    with pytest.raises(ValueError, match="positions"):
        pool.generate_batch([replace(item, max_codes=1)])
    with pytest.raises(ValueError, match="slot"):
        pool.generate_batch([replace(item, slot=pool.scratch_slot)])
    with pytest.raises(ValueError, match="slot"):
        pool.release_slot(pool.scratch_slot)
    assert pool.acquire_slot() == 0
    pool.release_slot(0)
    with pytest.raises(ValueError, match="not in use"):
        pool.release_slot(0)


def test_only_nonempty_decisions_and_input_end_gather(
    hooks: NexTickTalkerHooks,
) -> None:
    bypass = session_append({"is_decision": False, "token_ids": [YES]})
    silent = session_append(decision())
    speech = session_append(decision(HEL))
    end = session_append({}, eos=True)
    assert not hooks.gathers_peers(bypass.payload, bypass.chunk)
    assert not hooks.gathers_peers(silent.payload, silent.chunk)
    assert hooks.gathers_peers(speech.payload, speech.chunk)
    assert hooks.gathers_peers(end.payload, end.chunk)


def test_only_idle_speakers_wait_to_gather(hooks: NexTickTalkerHooks) -> None:
    scheduler = SessionScheduler(hooks, max_open_sessions=2, batch_sessions=True)
    stages = ("talker", "speech")
    first, second = SessionIdentity("a"), SessionIdentity("b")

    def message(name: str, op: SessionOperation) -> IncomingMessage:
        request = OmniRequest(None, metadata={SESSION_METADATA_KEY: op.to_dict()})
        return IncomingMessage(
            name, "new_request", StagePayload(name, request, decision(YES, DOT))
        )

    for identity in (first, second):
        scheduler.inbox.put(
            message(identity.id, SessionOperation("open", identity, stages))
        )
        scheduler.compute(scheduler.inbox.get_nowait().data)
    chunk = session_append(decision()).chunk
    scheduler.inbox.put(message("a0", SessionOperation("append", first, stages, chunk)))
    current = scheduler.inbox.get_nowait()
    scheduler.inbox.put(
        message("b0", SessionOperation("append", second, stages, chunk))
    )
    with closing(asyncio.new_event_loop()) as loop:
        scheduler.run_batch([current], loop)
    assert scheduler.outbox.get_nowait().type == "result"
    queued = scheduler.inbox.get_nowait()
    peer = message(
        "a1", SessionOperation("append", first, stages, replace(chunk, seq=1))
    )
    scheduler.register_operation(peer)
    with (
        patch("time.monotonic", return_value=1.0),
        patch.object(scheduler.inbox, "get_nowait", side_effect=queue.Empty),
        patch.object(scheduler.inbox, "get", return_value=peer) as wait,
    ):
        assert scheduler.is_backlogged
        assert scheduler.collect_batch(queued) == [queued]
        wait.assert_not_called()
        scheduler.is_backlogged = False
        assert scheduler.collect_batch(queued) == [queued, peer]
        wait.assert_called_once_with(timeout=pytest.approx(0.012))
    scheduler.release_sessions_on_scheduler_stop()


def test_pool_rolls_over_before_a_long_unit_would_exceed_capacity(
    decoder: TalkerDecoder, bundle: NexTickBundle, tokenizer: PreTrainedTokenizerFast
) -> None:
    pool = BatchedTalkerPool(decoder, max_slots=1, max_positions=10, greedy=True)
    hooks = NexTickTalkerHooks(decoder, bundle, tokenizer, pool=pool)
    state = TalkerSessionState()
    first = hooks.unit(state, decision(HEL, LO, COMMA))
    assert not first["end_of_turn"] and not pool.free_slots
    last = hooks.unit(state, decision(WORLD, HEL, LO, DOT, YES, TURN_EOS))
    assert last["text"] == " worldHello.Yes"
    assert last["ends_previous_turn"] and last["speech_turn_start"]
    assert last["end_of_turn"] and pool.free_slots == [0]


def test_pool_batches_speakers_and_recycles_only_finished_turns(
    decoder: TalkerDecoder, bundle: NexTickBundle, tokenizer: PreTrainedTokenizerFast
) -> None:
    pool = BatchedTalkerPool(decoder, max_slots=2, greedy=True)
    hooks = NexTickTalkerHooks(
        decoder,
        bundle,
        tokenizer,
        pool=pool,
        settings=NexTickTalkerSettings(first_unit_min_tokens=2),
    )
    first, second, overflow, idle = [SessionIdentity(str(i)) for i in range(4)]
    for identity in (first, second, overflow, idle):
        hooks.open(identity, OmniRequest(None))
    assert len(pool.free_slots) == 2
    assert hooks.unit(hooks.states[first], decision(HEL))["is_listen"]
    assert len(pool.free_slots) == 2
    appends = [
        session_append(decision(LO, COMMA), identity=first),
        session_append({"is_decision": False}, identity=idle),
        session_append(decision(HAN, HAN), identity=second),
        session_append(decision(YES, DOT), identity=overflow),
    ]
    with patch.object(pool, "generate_batch", wraps=pool.generate_batch) as generate:
        results = [payload.data for payload in hooks.append_batch(appends)]
        generate.assert_called_once()
        assert [item.slot for item in generate.call_args.args[0]] == [0, 1]
    assert [result["text"] for result in results] == ["Hello,", "", "你你", "Yes."]
    assert [result["speech_turn_start"] for result in results] == [
        True,
        False,
        True,
        True,
    ]
    assert not pool.free_slots and hooks.states[idle].turn is None
    for index, identity in ((0, first), (2, second), (3, overflow)):
        turn = hooks.states[identity].turn
        assert turn is not None and turn.units == 1
        assert turn.codes == len(results[index]["codec_tokens"])
        assert (
            turn.position == len(results[index]["talker_conditions"]) + 1 + turn.codes
        )
    dynamic = hooks.states[overflow].turn
    assert dynamic is not None and dynamic.slot is None
    assert dynamic.past.get_seq_length() == dynamic.position
    assert hooks.unit(hooks.states[second], decision(TURN_EOS))["end_of_turn"]
    assert pool.free_slots == [1]
    hooks.unit(hooks.states[overflow], decision(WORLD, HEL, LO, DOT))
    assert dynamic.units == 2 and dynamic.past.get_seq_length() == dynamic.position
    assert hooks.states[overflow].turn is dynamic and pool.free_slots == [1]
    hooks.unit(hooks.states[idle], decision(HEL, LO, COMMA))
    assert hooks.states[idle].turn.slot == 1
    hooks.close(first)
    hooks.close(first)
    assert pool.free_slots == [0]
    cut = hooks.unit(hooks.states[idle], decision(seconds=0.64), pcm=LOUD_FRAME * 2)
    assert cut["is_speech_cut"] and sorted(pool.free_slots) == [0, 1]
    hooks.close(overflow)
    for _ in range(3):
        hooks.open(first, OmniRequest(None))
        assert hooks.unit(hooks.states[first], decision(YES, DOT))["speech_turn_start"]
        hooks.close(first)
        assert sorted(pool.free_slots) == [0, 1]


def test_pooled_pause_flush_and_failed_decode_release_slots(
    decoder: TalkerDecoder, bundle: NexTickBundle, tokenizer: PreTrainedTokenizerFast
) -> None:
    pool = BatchedTalkerPool(decoder, max_slots=1, greedy=True)
    hooks = NexTickTalkerHooks(
        decoder,
        bundle,
        tokenizer,
        pool=pool,
        settings=NexTickTalkerSettings(first_unit_min_tokens=2),
    )
    hooks.open(IDENTITY, OmniRequest(None))
    hooks.append_batch([session_append(decision(YES))])
    assert pool.free_slots == [0]
    first = hooks.append_batch([session_append(decision(seconds=0.48))])[0].data
    assert first["speech_turn_start"] and first["text"] == "Yes" and not pool.free_slots
    closed = hooks.append_batch([session_append(decision(seconds=1.44))])[0].data
    assert closed["end_of_turn"] and pool.free_slots == [0]
    with patch.object(
        pool, "generate_batch", side_effect=RuntimeError("decode failed")
    ):
        with pytest.raises(RuntimeError, match="decode failed"):
            hooks.append_batch([session_append(decision(YES, DOT))])
    assert pool.free_slots == [0] and hooks.states[IDENTITY].turn is None
    final = hooks.append_batch([session_append(decision(YES, TURN_EOS))])[0].data
    assert (
        final["end_of_turn"] and final["speech_turn_start"] and pool.free_slots == [0]
    )


def test_thinker_distinguishes_waiting_from_a_decision(bundle: NexTickBundle) -> None:
    adapter = NexTickThinkerAdapter(bundle, vocab_size=152064)
    adapter.open(IDENTITY, OmniRequest(None))
    append = session_append(
        dict(
            frames=torch.zeros(2, 8),
            speech_flags=[False, False],
            unit_end_seconds=0.16,
            is_last=False,
        )
    )
    assert adapter.prepare_unit(
        IDENTITY, append.chunk, append.payload
    ).bypass_generation
    assert append.payload.data == {"is_decision": False}
    step = NexTickStep(
        eos_probability=0.9,
        eos_logit=1,
        text_token_id=YES,
        model_token_id=CHUNK_EOS,
        token_id=CHUNK_EOS,
        window_logits=[0.0],
    )
    for ids in ([CHUNK_EOS], [YES, TURN_EOS, WORLD, CHUNK_EOS]):
        record = adapter.close_decision(
            NexTickDecisionRequestData(output_ids=ids, steps=[step])
        )
        assert record["is_decision"] is True
        assert record["end_of_turn"] is (TURN_EOS in ids)
        assert record["token_ids"] == ids[:-1]


def test_tools_and_control_tokens_never_reach_speech(hooks: NexTickTalkerHooks) -> None:
    state = TalkerSessionState()
    first = hooks.unit(
        state, decision(PAD, WINDOW, CHUNK_EOS, 151_667, TOOL_START, FIRST_BYTE)
    )
    assert first["is_listen"] and state.in_tool_call
    assert not first["delegates"]
    hooks.unit(state, {"is_decision": False})
    last = hooks.unit(
        state,
        decision(
            OTHER_BYTES,
            TOOL_END,
            TOOL_START,
            YES,
            TOOL_END,
            TOOL_END,
            HEL,
            LO,
            WINDOW,
            TURN_EOS,
            WORLD,
        ),
    )
    assert last["text"] == "Hello" and last["delegates"] == ["你", "Yes"]
    assert last["talker_conditions"] == [HEL, LO, 151717]
    assert last["end_of_turn"] and not last["is_speech_cut"]
    assert not state.in_tool_call and state.turn is None
    assert not state.pending_tokens and not state.pending_raw_ids


def test_tool_span_after_mid_tick_turn_end_stays_private(
    hooks: NexTickTalkerHooks,
) -> None:
    state = TalkerSessionState()
    ended = hooks.unit(state, decision(YES, TURN_EOS, TOOL_START, HEL))
    assert ended["text"] == "Yes" and ended["end_of_turn"]
    following = hooks.unit(state, decision(LO, TOOL_END, WORLD, TURN_EOS))
    assert following["delegates"] == ["Hello"]
    assert following["text"] == " world" and following["speech_turn_start"]
    assert following["talker_conditions"] == [WORLD, 151717]


def test_coalescing_at_word_boundaries_and_deadlines(hooks: NexTickTalkerHooks) -> None:
    state = TalkerSessionState()
    assert hooks.unit(state, decision(HEL))["is_listen"]
    assert hooks.unit(state, decision(LO, seconds=0.32))["is_listen"]
    assert state.pending_since_seconds == 0.16
    first = hooks.unit(state, decision(WORLD, seconds=0.48))
    assert first["speech_turn_start"] and first["text"] == "Hello"
    assert state.pending_tokens == state.pending_raw_ids == [WORLD]
    assert state.pending_since_seconds == 0.48
    assert hooks.unit(state, decision(HEL, LO, YES, seconds=0.64))["is_listen"]
    middle = hooks.unit(state, decision(HAN, seconds=0.8))
    assert middle["text"] == " worldHelloYes" and not middle["speech_turn_start"]
    assert state.pending_tokens == [HAN] and state.pending_since_seconds == 0.8
    assert hooks.unit(state, decision(HEL, seconds=1.12))["is_listen"]
    timed = hooks.unit(state, decision(LO, seconds=1.28))
    assert timed["text"] == "你Hello" and not timed["end_of_turn"]
    assert state.pending_since_seconds is None
    final = hooks.unit(state, decision(TURN_EOS, seconds=1.44))
    assert final["talker_conditions"] == [151717] and not final["is_speech_cut"]
    assert final["end_of_turn"] and state.turn is None


def test_word_boundary_inside_one_decision(hooks: NexTickTalkerHooks) -> None:
    state = TalkerSessionState()
    hooks.unit(state, decision(HEL))
    first = hooks.unit(state, decision(LO, WORLD, seconds=0.32))
    assert first["text"] == "Hello" and first["speech_turn_start"]
    assert state.pending_raw_ids == [WORLD]
    assert hooks.unit(state, decision(TURN_EOS))["text"] == " world"


def test_first_unit_timeout_clause_and_immediate_mode(
    hooks: NexTickTalkerHooks,
) -> None:
    state = TalkerSessionState()
    hooks.unit(state, decision(HEL, seconds=0.32))
    first = hooks.unit(state, decision(LO, seconds=0.64))
    assert first["text"] == "Hello" and first["speech_turn_start"]
    assert not hooks.unit(state, decision(WORLD, seconds=0.8))["talker_conditions"]
    clause = hooks.unit(state, decision(HEL, LO, DOT, seconds=0.96))
    assert clause["text"] == " worldHello."
    assert hooks.unit(TalkerSessionState(), decision(COMMA))["speech_turn_start"]
    assert hooks.unit(TalkerSessionState(), decision(HAN, HAN))["text"] == "你你"
    hooks.settings = NexTickTalkerSettings(first_unit_min_tokens=1, unit_min_tokens=1)
    immediate = TalkerSessionState()
    assert hooks.unit(immediate, decision(HEL))["text"] == "Hel"
    assert hooks.unit(immediate, decision(LO))["text"] == "lo"
    assert not immediate.pending_tokens


def test_split_utf8_survives_deadline_and_incomplete_tail(
    hooks: NexTickTalkerHooks,
) -> None:
    state = TalkerSessionState()
    hooks.unit(state, decision(YES))
    incomplete = hooks.unit(state, decision(FIRST_BYTE, seconds=1.12))
    assert not incomplete["talker_conditions"] and state.turn is None
    complete = hooks.unit(state, decision(OTHER_BYTES, seconds=1.28))
    assert complete["text"] == "Yes你"
    assert complete["talker_conditions"] == [YES, FIRST_BYTE, OTHER_BYTES]
    result = hooks.unit(state, decision(WORLD, FIRST_BYTE, TURN_EOS))
    assert result["text"] == " world"
    assert result["talker_conditions"] == [WORLD, 151717]
    assert state.turn is None and not state.pending_tokens


@pytest.mark.parametrize("eos", [False, True])
def test_one_token_reply_and_silent_tail(hooks: NexTickTalkerHooks, eos: bool) -> None:
    state = TalkerSessionState()
    held = hooks.unit(state, decision(YES))
    assert held["is_listen"] and not held["end_of_turn"]
    assert not hooks.unit(state, {"is_decision": False})["end_of_turn"]
    flushed = hooks.unit(state, {} if eos else decision(seconds=1.44), eos=eos)
    assert flushed["text"] == "Yes" and flushed["talker_conditions"] == [YES]
    assert flushed["speech_turn_start"] and flushed["end_of_turn"]
    assert not flushed["is_speech_cut"] and not flushed["is_listen"]
    assert state.turn is None
    silent = hooks.unit(state, decision(), eos=eos)
    assert silent["is_listen"] and not silent["is_speech_cut"]
    assert not silent["end_of_turn"] and not silent["codec_tokens"]


def test_empty_decisions_preserve_words_and_turn(hooks: NexTickTalkerHooks) -> None:
    """An inter-word pause used to drop the next word and split one reply into multiple turns."""
    state = TalkerSessionState()
    first = hooks.unit(state, decision(HEL, LO, COMMA))
    turn = state.turn
    assert first["speech_turn_start"] and turn is not None
    hooks.unit(state, decision(WORLD, seconds=0.32))
    for seconds in (0.48, 0.64):
        pause = hooks.unit(state, decision(seconds=seconds))
        assert pause["is_listen"] and not pause["end_of_turn"]
        assert not pause["codec_tokens"] and not pause["is_speech_cut"]
        assert state.turn is turn and turn.units == 1
        assert state.pending_tokens == state.pending_raw_ids == [WORLD]
        assert state.pending_since_seconds == 0.32
    middle = hooks.unit(state, decision(seconds=0.80))
    assert middle["talker_conditions"] == [WORLD]
    assert not middle["speech_turn_start"] and not middle["end_of_turn"]
    assert state.turn is turn and turn.units == 2
    assert not state.pending_tokens and state.last_spoken_seconds == 0.32
    pause = hooks.unit(state, decision(seconds=0.96))
    assert pause["is_listen"] and not pause["end_of_turn"]
    assert state.turn is turn
    last = hooks.unit(state, decision(HAN, TURN_EOS, seconds=1.12))
    assert first["text"] + middle["text"] + last["text"] == "Hello, world你"
    assert last["end_of_turn"] and not last["is_speech_cut"]
    assert not last["speech_turn_start"] and state.turn is None
    assert state.last_spoken_seconds is None


def test_opening_deadline_and_quiet_close_use_separate_clocks(
    hooks: NexTickTalkerHooks,
) -> None:
    state = TalkerSessionState()
    hooks.unit(state, decision(YES))
    pause = hooks.unit(state, decision(seconds=0.32))
    assert pause["is_listen"] and state.pending_tokens == [YES]
    first = hooks.unit(state, decision(seconds=0.48))
    assert first["text"] == "Yes" and first["speech_turn_start"]
    assert not first["end_of_turn"] and state.last_spoken_seconds == 0.16
    assert not hooks.unit(state, decision(seconds=1.28))["end_of_turn"]
    end = hooks.unit(state, decision(seconds=1.44))
    assert end["end_of_turn"] and not end["is_speech_cut"]
    assert end["is_listen"] and not end["codec_tokens"]
    assert state.turn is None and state.last_spoken_seconds is None


def test_quiet_timeout_finishes_remaining_words(hooks: NexTickTalkerHooks) -> None:
    state = TalkerSessionState()
    hooks.unit(state, decision(HEL, LO, COMMA))
    hooks.unit(state, decision(WORLD, FIRST_BYTE, seconds=0.32))
    final = hooks.unit(state, decision(seconds=1.76))
    assert final["text"] == " world" and final["talker_conditions"] == [WORLD]
    assert final["end_of_turn"] and not final["is_speech_cut"]
    assert not final["speech_turn_start"] and not final["is_listen"]
    assert state.turn is None and state.last_spoken_seconds is None
    assert not state.pending_raw_ids and not state.pending_tokens


def test_position_limit_keeps_silence_clock_for_buffered_word(
    hooks: NexTickTalkerHooks,
) -> None:
    hooks.spec = replace(hooks.spec, max_position_embeddings=8, max_codes_final_unit=5)
    state = TalkerSessionState()
    capped = hooks.unit(state, decision(HEL, LO, WORLD))
    assert capped["text"] == "Hello" and capped["end_of_turn"]
    assert state.turn is None and state.pending_tokens == [WORLD]
    reply = hooks.unit(state, decision(seconds=1.44))
    assert reply["text"] == " world" and reply["speech_turn_start"]
    assert reply["end_of_turn"] and not reply["is_speech_cut"]


def test_pause_flushes_only_complete_utf8_prefix(hooks: NexTickTalkerHooks) -> None:
    state = TalkerSessionState()
    hooks.unit(state, decision(HEL, LO, COMMA))
    hooks.unit(state, decision(WORLD, FIRST_BYTE, seconds=0.32))
    middle = hooks.unit(state, decision(seconds=0.8))
    assert middle["text"] == " world" and not middle["end_of_turn"]
    assert state.pending_tokens == state.pending_raw_ids == [FIRST_BYTE]
    final = hooks.unit(state, decision(OTHER_BYTES, TURN_EOS, seconds=0.96))
    assert final["text"] == "你" and not final["speech_turn_start"]
    assert final["talker_conditions"] == [FIRST_BYTE, OTHER_BYTES, 151717]


@pytest.mark.parametrize("pending", [False, True])
def test_input_end_flushes_pending_or_cuts_an_open_turn(
    hooks: NexTickTalkerHooks, pending: bool
) -> None:
    state = TalkerSessionState()
    hooks.unit(state, decision(HEL, LO, COMMA))
    if pending:
        hooks.unit(state, decision(WORLD))
    else:
        pass
    final = hooks.unit(state, {}, eos=True)
    assert final["end_of_turn"] and final["is_speech_cut"] is not pending
    assert final["text"] == (" world" if pending else "")
    assert not final["speech_turn_start"] and not final["ends_previous_turn"]
    assert not state.pending_tokens and state.turn is None


@pytest.fixture
def speech() -> SpeechHooks:
    runtime = Mock()
    runtime.held.return_value = ResourceUsage()
    runtime.synthesize_batch.side_effect = lambda requests: [
        (index, np.ones(2, dtype=np.float32) / 2) for index in range(len(requests))
    ]
    stage = SpeechHooks(runtime, b"prompt", gather_window_ms=0)
    stage.open(IDENTITY, OmniRequest(None))
    return stage


def append_message(name: str, append: SessionAppend) -> IncomingMessage:
    operation = SessionOperation(
        "append", append.context.session_identity, ("talker", "speech"), append.chunk
    )
    request = OmniRequest(None, metadata={SESSION_METADATA_KEY: operation.to_dict()})
    return IncomingMessage(
        name, "new_request", StagePayload(name, request, append.payload.data)
    )


@pytest.mark.parametrize("stage", ["talker", "speech"])
def test_idle_session_completes_while_another_synthesizes(
    stage: Literal["talker", "speech"], hooks: NexTickTalkerHooks, speech: SpeechHooks
) -> None:
    """A blocked speaking batch used to hold every other session's silent replies."""
    busy, idle = SessionIdentity("busy"), SessionIdentity("idle")
    entered, release = threading.Event(), threading.Event()

    def block_synthesis(
        batch: list[SynthesisRequest] | list[tuple[TalkerSessionState, SpeechUnit]],
    ) -> list[tuple[int, None]] | None:
        if not batch:
            return []
        else:
            assert len(batch) == 1
        entered.set()
        assert release.wait(5)
        return [(0, None)] if stage == "speech" else None

    if stage == "speech":
        scheduler = SessionScheduler(speech)
        target = speech.runtime
        spoken = dict(silent_unit(), text="Yes", codec_tokens=[1], is_listen=False)
        silent = dict(silent_unit(), delegates=["tool"])
    else:
        scheduler = SessionScheduler(hooks)
        target = hooks
        spoken, silent = decision(YES, DOT), decision()
    for identity in (busy, idle):
        scheduler.open_session(identity, OmniRequest(None))
    worker = threading.Thread(target=scheduler.start, daemon=True)
    with patch.object(target, "synthesize_batch", side_effect=block_synthesis) as synth:
        worker.start()
        try:
            scheduler.inbox.put(
                append_message("a", session_append(spoken, identity=busy))
            )
            assert entered.wait(3)
            # Even silence on A must stay behind its running append.
            scheduler.inbox.put(
                append_message("a1", session_append(silent, identity=busy))
            )
            assert scheduler.inbox.qsize() == 1
            message = append_message(
                "b", session_append(silent, identity=idle, pcm=LOUD_FRAME)
            )
            start = time.monotonic()
            scheduler.inbox.put(message)
            if stage == "speech":
                stream = scheduler.outbox.get(timeout=0.5)
                assert (stream.request_id, stream.type) == ("b", "stream")
                voice = TimedChunk.from_dict(stream.data)
                assert voice.modality == "voice" and voice.payload["pcm"] == b""
                assert voice.payload["delegates"] == ["tool"]
            else:
                pass
            result = scheduler.outbox.get(timeout=0.5)
            assert time.monotonic() - start < 0.5
            assert not release.is_set() and (result.request_id, result.type) == (
                "b",
                "result",
            )
            if stage == "talker":
                assert result.data.data == silent_unit()
                assert hooks.states[idle].user_speech_run_frames == 1
            else:
                assert result.data.data is None
            synth.assert_called_once()
            assert "b" not in scheduler.arrivals_by_request_id
            assert "b" not in scheduler.append_cancel_events
            assert idle not in scheduler.cursors_by_session
            release.set()
            for request_id in ("a", "a1"):
                if stage == "speech":
                    stream = scheduler.outbox.get(timeout=2)
                    assert (stream.request_id, stream.type) == (request_id, "stream")
                else:
                    pass
                result = scheduler.outbox.get(timeout=2)
                assert (result.request_id, result.type) == (request_id, "result")
            assert (
                not scheduler.arrivals_by_request_id
                and not scheduler.append_cancel_events
            )
        finally:
            release.set()
            scheduler.stop()
            worker.join(timeout=3)
        assert not worker.is_alive()


def test_fast_append_declines_without_mutating_state(
    hooks: NexTickTalkerHooks, speech: SpeechHooks
) -> None:
    hooks.open(IDENTITY, OmniRequest(None))
    state = hooks.states[IDENTITY]
    bypass = {"is_decision": False}
    for append in (
        session_append(decision(HEL), pcm=LOUD_FRAME),
        session_append(bypass, pcm=LOUD_FRAME, eos=True),
        session_append(bypass, pcm=b"x"),
    ):
        assert hooks.try_fast_append(append) is None
    assert state.user_speech_run_frames == 0
    assert (
        hooks.try_fast_append(session_append(bypass, pcm=LOUD_FRAME)).data
        == silent_unit()
    )
    hooks.unit(state, decision(HEL))
    assert (
        state.pending_tokens
        and hooks.try_fast_append(session_append(decision())) is None
    )
    hooks.unit(state, decision(LO, COMMA))
    # Mid-turn non-decision ticks still use the fast path and observe user speech on CPU.
    assert (
        state.turn
        and hooks.try_fast_append(session_append(bypass, pcm=LOUD_FRAME)).data
        == silent_unit()
    )
    assert state.user_speech_run_frames == 2 and state.user_spoke_since_last_spoken
    # A silent decision past the silence/barge-in timeout declines fast path without mutating state.
    assert (
        hooks.try_fast_append(
            session_append(
                {"is_decision": True, "token_ids": [], "decision_end_seconds": 5.0},
                pcm=LOUD_FRAME,
            )
        )
        is None
    )
    assert state.user_speech_run_frames == 2
    for append in (
        session_append(silent_unit(), eos=True),
        session_append(dict(silent_unit(), ends_previous_turn=True)),
        session_append(dict(silent_unit(), end_of_turn=True)),
        session_append(dict(silent_unit(), codec_tokens=[2])),
        session_append(dict(silent_unit(), is_listen=False, talker_conditions=[HEL])),
    ):
        assert speech.try_fast_append(append) is None
        append.context.emit.assert_not_called()
    speech.runtime.synthesize_batch.assert_not_called()


def test_fast_append_respects_fragments_and_queued_predecessors(
    hooks: NexTickTalkerHooks,
) -> None:
    scheduler = SessionScheduler(hooks)
    scheduler.open_session(IDENTITY, OmniRequest(None))
    session = scheduler.open_sessions[IDENTITY]
    append = session_append(decision(), pcm=LOUD_FRAME)
    session.fragments.append(append.chunk)
    scheduler.inbox.put(append_message("fragmented", append))
    assert session.fragments == [append.chunk]
    session.fragments.clear()
    scheduler.inbox.put(append_message("later", append))
    assert scheduler.inbox.qsize() == 2 and scheduler.outbox.empty()
    assert hooks.states[IDENTITY].user_speech_run_frames == 0
    scheduler.stop()


def test_fast_append_failure_closes_only_failed_session(
    hooks: NexTickTalkerHooks,
) -> None:
    scheduler = SessionScheduler(hooks)
    other = SessionIdentity("other")
    for identity in (IDENTITY, other):
        scheduler.open_session(identity, OmniRequest(None))
    with patch.object(hooks, "observe_pcm", side_effect=ValueError("bad PCM")):
        scheduler.inbox.put(append_message("fail", session_append(decision())))
    error = scheduler.outbox.get_nowait()
    assert error.type == "error" and str(error.data) == "bad PCM"
    assert list(hooks.states) == [other] and list(scheduler.open_sessions) == [other]
    assert not scheduler.arrivals_by_request_id and not scheduler.append_cancel_events
    assert scheduler.inbox.empty()
    scheduler.stop()


def test_abort_and_shutdown_during_fast_append(hooks: NexTickTalkerHooks) -> None:
    scheduler = SessionScheduler(hooks)
    scheduler.open_session(IDENTITY, OmniRequest(None))
    entered, release = threading.Event(), threading.Event()

    def observe(state: TalkerSessionState, pcm: bytes) -> None:
        entered.set()
        assert release.wait(3)

    with patch.object(hooks, "observe_pcm", side_effect=observe):
        message = append_message("fast", session_append(decision()))
        producer = threading.Thread(
            target=scheduler.inbox.put, args=(message,), daemon=True
        )
        producer.start()
        try:
            assert entered.wait(2)
            scheduler.abort("fast")
            assert scheduler.append_cancel_events["fast"].is_set()
            scheduler.stop()
        finally:
            release.set()
            producer.join(timeout=2)
    assert not producer.is_alive()
    assert scheduler.outbox.empty() and not scheduler.open_sessions
    assert not scheduler.cursors_by_session and not scheduler.arrivals_by_request_id
    assert not scheduler.append_cancel_events and not hooks.states


def test_inter_word_pauses_emit_one_voice_response(
    hooks: NexTickTalkerHooks, speech: SpeechHooks
) -> None:
    """A short pause used to restart the vocoder and create another response for the same sentence."""
    hooks.open(IDENTITY, OmniRequest(None))
    converter = NexTickVoiceOutput()
    spoken = {1: (HEL, LO, COMMA), 3: (WORLD,), 8: (DOT,)}
    events: list[OutputEvent] = []
    # Eight quiet decisions after the period reach the normal turn timeout.
    for tick in range(1, 17):
        record = decision(*spoken.get(tick, ()), seconds=tick * 0.16)
        append = session_append(record, pcm=QUIET_FRAME * 2)
        hooks.append_batch([append])
        speech.append_batch([append])
        (chunk,) = append.context.emit.call_args.args
        assert chunk.turn == 0
        output = OutputChunk(
            session_identity=IDENTITY, input_seq=tick, **chunk.to_dict()
        )
        events.extend(converter(output))
    (start,) = [event for event in events if isinstance(event, ResponseStarted)]
    (end,) = [event for event in events if isinstance(event, ResponseFinished)]
    assert start.response_id == end.response_id
    assert end.text == "Hello, world." and end.has_audio and end.status == "completed"


def test_bypass_and_barge_in_through_native_speech(
    hooks: NexTickTalkerHooks, speech: SpeechHooks
) -> None:
    hooks.open(IDENTITY, OmniRequest(None))
    state = hooks.states[IDENTITY]
    appends = [
        session_append(decision(HEL, LO, COMMA)),
        session_append(decision(WORLD, seconds=0.32)),
        session_append({"is_decision": False}, pcm=LOUD_FRAME * 2),
        session_append(decision(seconds=0.64), pcm=QUIET_FRAME * 2),
        session_append(decision(seconds=0.80)),
    ]
    with patch.object(
        hooks.decoder, "generate_unit", wraps=hooks.decoder.generate_unit
    ) as generate:
        for index, append in enumerate(appends):
            (payload,) = hooks.append_batch([append])
            assert set(payload.data) == SPEECH_KEYS
            assert vocoder_runs_unit(payload, append.chunk) == (index in (0, 4))
            if index in (2, 3):
                assert state.turn is not None and state.turn.units == 1
                assert state.pending_tokens == [WORLD]
                assert state.user_spoke_since_last_spoken
                assert state.user_audio is None
                assert not payload.data["end_of_turn"]
            elif index == 4:
                assert state.turn is None and not state.pending_raw_ids
                assert not state.pending_tokens and state.pending_since_seconds is None
                assert state.last_spoken_seconds is None
                assert not state.user_spoke_since_last_spoken
                assert payload.data["is_speech_cut"] and payload.data["is_listen"]
                assert (
                    not payload.data["ends_previous_turn"]
                    and not payload.data["codec_tokens"]
                )
            else:
                pass
            speech.append_batch([append])
            (voice,) = append.context.emit.call_args.args
            assert voice.modality == "voice"
            assert voice.payload["is_speech_cut"] == (index == 4)
            assert voice.payload["end_of_turn"] == (index == 4)
        generate.assert_called_once()
    requests = [
        request
        for call in speech.runtime.synthesize_batch.call_args_list
        for request in call.args[0]
    ]
    assert [(request.is_turn_start, request.end_of_turn) for request in requests] == [
        (True, False),
        (False, True),
    ]
    assert not requests[-1].codec_token_ids
    new = hooks.unit(state, decision(YES, TURN_EOS, seconds=0.96))
    assert new["speech_turn_start"] and new["text"] == "Yes"


def test_user_onset_across_chunks_and_resumed_speech(hooks: NexTickTalkerHooks) -> None:
    state = TalkerSessionState()
    bypass = {"is_decision": False}
    hooks.unit(state, bypass, pcm=LOUD_FRAME * 2)
    assert not state.user_spoke_since_last_spoken
    hooks.unit(state, decision(HEL, LO, COMMA), pcm=QUIET_FRAME * 2)
    hooks.unit(state, bypass, pcm=LOUD_FRAME + QUIET_FRAME)
    hooks.unit(state, decision(seconds=0.48), pcm=QUIET_FRAME + LOUD_FRAME)
    assert state.user_speech_run_frames == 1
    assert not state.user_spoke_since_last_spoken
    hooks.unit(state, bypass, pcm=LOUD_FRAME + QUIET_FRAME)
    assert state.user_speech_run_frames == 0 and state.user_spoke_since_last_spoken
    hooks.unit(state, decision(WORLD, seconds=0.8))
    assert state.last_spoken_seconds == 0.8 and not state.user_spoke_since_last_spoken
    flushed = hooks.unit(state, decision(seconds=1.28))
    assert flushed["text"] == " world" and not flushed["end_of_turn"]
    assert not flushed["speech_turn_start"] and not flushed["is_speech_cut"]


def test_barge_in_before_first_unit_drops_only_the_stub(
    hooks: NexTickTalkerHooks,
) -> None:
    state = TalkerSessionState()
    hooks.unit(state, decision(YES))
    hooks.unit(state, {"is_decision": False}, pcm=LOUD_FRAME * 2)
    dropped = hooks.unit(state, decision(seconds=0.64))
    assert dropped["is_listen"] and not dropped["end_of_turn"]
    assert not dropped["is_speech_cut"] and not dropped["talker_conditions"]
    assert state.turn is None and not state.pending_tokens and not state.pending_raw_ids
    assert state.last_spoken_seconds is None and not state.user_spoke_since_last_spoken
    new = hooks.unit(state, decision(HAN, TURN_EOS, seconds=0.8))
    assert new["text"] == "你" and new["speech_turn_start"]


@pytest.mark.parametrize("pending", [False, True])
def test_explicit_turn_end_wins_over_barge_in(
    hooks: NexTickTalkerHooks, pending: bool
) -> None:
    state = TalkerSessionState()
    hooks.unit(state, decision(HEL, LO, COMMA))
    if pending:
        hooks.unit(state, decision(WORLD, seconds=0.32))
    else:
        pass
    final = hooks.unit(state, decision(TURN_EOS, seconds=0.80), pcm=LOUD_FRAME * 2)
    assert final["talker_conditions"] == ([WORLD, 151717] if pending else [151717])
    assert final["end_of_turn"] and not final["is_speech_cut"]
    assert state.turn is None and state.last_spoken_seconds is None
    assert not state.user_spoke_since_last_spoken


@pytest.mark.parametrize("barge_in", [False, True])
def test_zero_timeouts_close_at_first_empty_decision(
    hooks: NexTickTalkerHooks, barge_in: bool
) -> None:
    hooks.settings = NexTickTalkerSettings(
        turn_silence_timeout_seconds=0.0, barge_in_silence_seconds=0.0
    )
    state = TalkerSessionState()
    hooks.unit(state, decision(HEL, LO, COMMA))
    bypass = hooks.unit(
        state, {"is_decision": False}, pcm=(LOUD_FRAME if barge_in else QUIET_FRAME) * 2
    )
    assert not bypass["end_of_turn"] and state.turn is not None
    closed = hooks.unit(state, decision(seconds=0.48))
    assert closed["end_of_turn"] and state.turn is None
    assert closed["is_speech_cut"] is barge_in


def test_pcm_ring_and_lazy_turn_prefix(
    decoder: TalkerDecoder, bundle: NexTickBundle, tokenizer: PreTrainedTokenizerFast
) -> None:
    encoder = Mock(spec=LazyAuTEncoder)
    encoder.encode_pcm.return_value = torch.ones(13, 16)
    hooks = NexTickTalkerHooks(
        decoder,
        bundle,
        tokenizer,
        aut_encoder=encoder,
        settings=NexTickTalkerSettings(user_audio_mode="aut", first_unit_min_tokens=2),
        static_caches=1,
    )
    hooks.open(IDENTITY, OmniRequest(None))
    other = SessionIdentity("other")
    hooks.open(other, OmniRequest(None))
    history = np.arange(53 * 2560, dtype=np.int16).reshape(53, 2560)
    for index, samples in enumerate(history):
        record = decision() if index % 2 else {"is_decision": False}
        if index == 51:
            record = decision(HEL)
        elif index == 52:
            record = decision(LO, COMMA)
        else:
            pass
        append = session_append(record, pcm=samples.tobytes())
        fast = hooks.try_fast_append(append)
        if index < 51:
            assert fast is append.payload
        else:
            assert fast is None
            hooks.append_batch([append])
        if index < 52:
            encoder.encode_pcm.assert_not_called()
            assert not vocoder_runs_unit(append.payload, append.chunk)
        else:
            pass
    encoder.encode_pcm.assert_called_once()
    (samples,) = encoder.encode_pcm.call_args.args
    assert samples.device.type == "cpu" and hooks.usage(IDENTITY).bytes == 512000
    torch.testing.assert_close(
        samples, torch.from_numpy(history[-50:].reshape(-1)).float() / 32768
    )
    turn = hooks.states[IDENTITY].turn
    assert turn is not None and turn.position == 13 + 3 + 1 + turn.codes
    bypass = session_append({"is_decision": False}, pcm=LOUD_FRAME * 2)
    hooks.append_batch([bypass])
    assert hooks.states[IDENTITY].user_spoke_since_last_spoken
    assert not hooks.states[other].user_spoke_since_last_spoken
    assert not vocoder_runs_unit(bypass.payload, bypass.chunk)
    hooks.append_batch(
        [
            session_append(decision(WORLD, TURN_EOS)),
            session_append(decision(), identity=other),
        ]
    )
    encoder.encode_pcm.assert_called_once()
    hooks.append_batch([session_append(decision(YES, TURN_EOS))])
    assert encoder.encode_pcm.call_count == 2
    assert hooks.states[other].received_samples == 1
    hooks.close(IDENTITY)
    hooks.close(other)
    assert not hooks.states and len(hooks.free_caches) == 1


def test_aut_one_pass_masks_partial_chunks_and_skips_text_shards(
    tmp_path: Path,
) -> None:
    config = Qwen3ASREncoderConfig(
        num_mel_bins=32,
        d_model=16,
        encoder_attention_heads=2,
        encoder_layers=1,
        encoder_ffn_dim=32,
        downsample_hidden_size=4,
        output_dim=16,
    )
    (tmp_path / "config.json").write_text(
        json.dumps({"thinker_config": {"audio_config": config.to_dict()}})
    )
    extractor = WhisperFeatureExtractor(feature_size=32)
    extractor.save_pretrained(tmp_path)
    reference = Qwen3ASREncoder(config).eval()
    tensors = {
        f"thinker.audio_tower.{name}": tensor
        for name, tensor in reference.state_dict().items()
    }
    for name in ("proj1", "proj2"):
        tensors[f"thinker.audio_tower.{name}.weight"] = torch.eye(16)
        tensors[f"thinker.audio_tower.{name}.bias"] = torch.ones(16)
    save_file(tensors, tmp_path / "audio.safetensors")
    index = {name: "audio.safetensors" for name in tensors}
    index["thinker.model.embed_tokens.weight"] = "unavailable-text-shard.safetensors"
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": index})
    )
    encoder = LazyAuTEncoder(
        tmp_path,
        device="cpu",
        dtype=torch.float32,
        condition_dim=16,
        user_audio_chunks=2,
    )
    signal = torch.linspace(-0.5, 0.5, 16_001)
    with patch.object(
        encoder.encoder, "forward", wraps=encoder.encoder.forward
    ) as forward:
        tokens = encoder.encode_pcm(signal)
        forward.assert_called_once()
    assert tokens.shape == (14, 16)
    features = forward.call_args.args[0]
    mask = forward.call_args.kwargs["input_features_mask"]
    assert mask.shape == (1, 200) and mask.sum().item() == 101
    assert not features[..., 101:].any()
    expected_features = extractor(
        signal.numpy(),
        sampling_rate=16_000,
        return_tensors="pt",
        padding="max_length",
        max_length=32_000,
    ).input_features
    torch.testing.assert_close(features[..., :101], expected_features[..., :101])
    with torch.inference_mode():
        hidden = reference(features, input_features_mask=mask).last_hidden_state
        torch.testing.assert_close(tokens, torch.nn.functional.gelu(hidden + 1) + 1)
    assert encoder.encode_pcm(torch.empty(0)).shape == (0, 16)
    full = torch.linspace(-1, 1, 40_000)
    torch.testing.assert_close(
        encoder.encode_pcm(full), encoder.encode_pcm(full[-32_000:])
    )
    with pytest.raises(ValueError, match="float32"):
        encoder.encode_pcm(torch.zeros(2, 8))


def voice(
    text: str = "",
    pcm: bytes = b"",
    *,
    final: bool = False,
    cut: bool = False,
    eos: bool = False,
) -> OutputChunk:
    return OutputChunk(
        session_identity=IDENTITY,
        seq=0,
        input_seq=0,
        modality="voice",
        t_start_ms=0,
        duration_ms=len(pcm) / 48,
        payload=dict(
            text=text,
            pcm=pcm,
            is_listen=not text,
            delegates=[],
            end_of_turn=final,
            is_speech_cut=cut,
        ),
        eos=eos,
    )


def test_voice_response_lifecycle_and_vocoder_tail() -> None:
    converter = NexTickVoiceOutput()
    assert not converter(voice())
    assert not converter(replace(voice("ignored"), modality="text"))
    first = converter(voice("Hello"))
    assert [type(event) for event in first] == [ResponseStarted, TextDelta]
    assert not converter(voice())
    middle = converter(voice(" world", b"\x01\x02"))
    assert [type(event) for event in middle] == [TextDelta, AudioDelta]
    assert middle[1].pcm == b"\x01\x02"
    last = converter(voice(pcm=b"\x03\x04", final=True))
    assert [type(event) for event in last] == [
        AudioDelta,
        TextFinished,
        AudioFinished,
        ResponseFinished,
    ]
    assert all(event.response_id == first[0].response_id for event in middle + last)
    assert last[-1].text == "Hello world" and last[-1].has_audio
    assert last[-1].status == "completed"
    new = converter(voice("Yes", eos=True))
    assert [type(event) for event in new] == [
        ResponseStarted,
        TextDelta,
        TextFinished,
        ResponseFinished,
    ]
    assert new[0].response_id != first[0].response_id
    assert new[-1].text == "Yes" and not new[-1].has_audio
    assert not converter(voice(final=True, eos=True))


@pytest.mark.parametrize(
    "eos,status,reason",
    [(False, "cancelled", "interrupted"), (True, "incomplete", "input_end")],
)
def test_voice_cut_finishes_once(eos: bool, status: str, reason: str) -> None:
    converter = NexTickVoiceOutput()
    converter(voice("Hi", b"\x00\x01"))
    events = converter(voice(final=True, cut=True, eos=eos))
    assert [type(event) for event in events] == [
        TextFinished,
        AudioFinished,
        ResponseFinished,
    ]
    assert (events[-1].status, events[-1].reason) == (status, reason)
    assert not converter(voice(final=True, eos=True))


@pytest.fixture
def codec() -> Mock:
    def stream_batch(chunks: list[StreamChunk]) -> list[tuple[bytes, StreamCaches]]:
        for chunk in chunks:
            chunk.caches[0]["history"].add_(1)
        return [(b"\x01\x00", chunk.caches) for chunk in chunks]

    model = Mock()
    model.resolve_reference_key.return_value = ("voice", b"voice")
    model.prepare_references.return_value = [Mock()]
    model.decode_stream = torch.cpu.current_stream()
    model.token2wav.device = torch.device("cpu")
    model.token2wav.flow.pre_lookahead_len = 3
    model.token2wav.flow.up_rate = 2
    model.token2wav.open_stream.return_value = ({"history": torch.zeros(4096)}, {})
    model.token2wav.stream_batch.side_effect = stream_batch
    return model


def test_lazy_vocoder_clones_only_planned_chunks_and_frees_on_reset(
    codec: Mock,
) -> None:
    runtime = MiniCPMOVocoderRuntime(
        codec,
        max_state_bytes_per_session=24_000,
        max_open_sessions=2,
        lazy_turn_caches=True,
    )
    first = runtime.open_session("first", reference_audio=b"voice")
    other = runtime.open_session("other", reference_audio=b"voice")
    assert first.caches is None and other.caches is None
    assert runtime.streams_per_forward([first, other]) == 1
    idle = runtime.held("first").bytes
    request = SynthesisRequest(
        session_id="first",
        codec_token_ids=[1] * CODEC_CHUNK_SIZE,
        is_turn_start=True,
        end_of_turn=False,
    )
    short = replace(request, session_id="other", codec_token_ids=[2])
    list(runtime.synthesize_batch([request, short]))
    assert first.caches is not None and other.caches is None
    assert runtime.held("first").bytes > idle
    assert first.caches[0]["history"].eq(1).all()
    assert not first.speaker.base_caches[0]["history"].count_nonzero()
    list(runtime.synthesize_batch([replace(request, is_turn_start=False)]))
    assert first.caches[0]["history"].eq(2).all()
    end = replace(request, codec_token_ids=[], is_turn_start=False, end_of_turn=True)
    list(runtime.synthesize_batch([end, replace(end, session_id="other")]))
    assert first.caches is None and other.caches is None
    assert runtime.held("first").bytes == idle
    list(runtime.synthesize_batch([request]))
    assert first.caches[0]["history"].eq(1).all()
    codec.token2wav.open_stream.assert_called_once()


@pytest.mark.parametrize(
    "config_cls,sessions,expected,lazy",
    [
        (NexTickSpeechPipelineConfig, 112, 32, True),
        (NexTickSpeechPipelineConfig, 4, 4, True),
        (MiniCPMODuplexPipelineConfig, 112, 112, False),
    ],
)
def test_speech_scheduler_uses_pipeline_cache_and_warmup_policy(
    codec: Mock,
    tmp_path: Path,
    config_cls: type[NexTickSpeechPipelineConfig] | type[MiniCPMODuplexPipelineConfig],
    sessions: int,
    expected: int,
    lazy: bool,
) -> None:
    prompt = tmp_path / "prompt.wav"
    prompt.write_bytes(b"voice")
    codec.default_prompt_wav = str(prompt)
    config = config_cls(model_path=str(tmp_path), max_sessions=sessions)
    with patch(
        "sglang_omni.models.minicpm_o.native_stages.MiniCPMOCode2Wav",
        return_value=codec,
    ):
        scheduler = create_speech_scheduler(
            config.model_path, device="cpu", **config.stage_factory_kwargs("speech")
        )
    scheduler.warm_up_serving_thread()
    codec.token2wav.warm_up_vocoder.assert_called_once_with(
        expected, 2 * (CODEC_CHUNK_SIZE + 3)
    )
    runtime = scheduler.session_hooks.runtime
    assert not runtime.sessions
    listener = runtime.open_session("listener", reference_audio=b"voice")
    assert (listener.caches is None) is lazy


def test_speech_variant_factory_signatures_and_deployment() -> None:
    assert EntryClass is Variants["text"] is NexTickPipelineConfig
    assert Variants["speech"] is NexTickSpeechPipelineConfig
    defaults = NexTickSpeechPipelineConfig(model_path="bundle")
    assert defaults.mps == "auto"
    talker = defaults.stage_factory_kwargs("talker")
    speech = defaults.stage_factory_kwargs("speech")
    assert talker["first_unit_min_tokens"] == 1 and talker["unit_min_tokens"] == 4
    assert talker["gather_window_ms"] == 12.0
    assert speech["dtype"] == "bfloat16" and speech["gather_window_ms"] == 15.0
    config = NexTickSpeechPipelineConfig(
        model_path="bundle",
        max_sessions=3,
        talker={
            "user_audio_mode": "none",
            "first_unit_min_tokens": 1,
            "unit_min_tokens": 1,
            "turn_silence_timeout_seconds": 1.6,
            "barge_in_silence_seconds": 0.64,
        },
        speech={"n_timesteps": 7, "batch_sessions": False, "gather_window_ms": 4},
    )
    assert config.session_route() == ["perception", "thinker", "talker", "speech"]
    assert config.terminal_stages == ["speech"]
    assert config.stage_named("thinker").engine.mem_fraction_static == 0.45
    assert config.stage_named("speech").env == {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT": "0",
    }
    _, stages = compile_logical_processes(config)
    placement = build_stage_placement_plan(config, stages_cfg=stages)
    topology = build_process_topology_plan(config, placement, stages_cfg=stages)
    assert [group.stage_names for group in topology.groups] == [
        ("thinker", "perception"),
        ("talker",),
        ("speech",),
    ]
    for name, factory in (
        ("talker", create_talker_scheduler),
        ("speech", create_speech_scheduler),
    ):
        assert (
            config.stage_named(name).factory_path
            == f"{factory.__module__}.{factory.__name__}"
        )
        kwargs = config.stage_factory_kwargs(name)
        inspect.signature(factory).bind(model_path=config.model_path, **kwargs)
        assert kwargs["max_open_sessions"] == 3
    assert config.stage_factory_kwargs("speech")["n_timesteps"] == 7
    assert config.stage_factory_kwargs("talker")["user_audio_mode"] == "none"
    assert config.stage_factory_kwargs("talker")["turn_silence_timeout_seconds"] == 1.6
    assert config.stage_factory_kwargs("talker")["barge_in_silence_seconds"] == 0.64
    client = Mock(spec=Client)
    speech = deployment(client, config)
    assert speech.capabilities.output_modalities == ("audio", "text")
    assert speech.capabilities.output_sample_rate_hz == 24_000
    assert (
        speech.capabilities.native_unit_ms == 160
        and speech.capabilities.tail_policy == "flush"
    )
    assert isinstance(speech.adapter_factory().output_converter, NexTickVoiceOutput)
    text = deployment(client, EntryClass(model_path="bundle"))
    assert text.capabilities.output_modalities == ("text",)
    assert isinstance(text.adapter_factory().output_converter, NexTickOutput)
