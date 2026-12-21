# SPDX-License-Identifier: Apache-2.0
"""Check streaming encoder parity, batching and delivery to the Thinker."""

from __future__ import annotations

import asyncio
import json
import queue
import threading
import time
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file

from sglang_omni.config.placement import build_stage_placement_plan
from sglang_omni.config.topology import (
    build_process_topology_plan,
    compile_logical_processes,
)
from sglang_omni.models.nextick.audio import (
    NEMO_LAYER_RENAMES,
    NEMO_PREFIX_RENAMES,
    NexTickAudioEncoder,
    NexTickAudioFrontend,
    nemo_encoder_config,
)
from sglang_omni.models.nextick.bundle import NexTickBundle
from sglang_omni.models.nextick.config import NexTickPipelineConfig
from sglang_omni.models.nextick.decision import SpeechOnsetRule
from sglang_omni.models.nextick.perception_stage import (
    NexTickPerceptionHooks,
    NexTickPerceptionScheduler,
    create_perception,
)
from sglang_omni.pipeline.mp_runner import resolve_same_process_targets
from sglang_omni.platforms import current_platform
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import (
    SESSION_METADATA_KEY,
    SessionIdentity,
    SessionOperation,
    TimedChunk,
)
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.session import SessionAppend, SessionContext
from sglang_omni.vendor.nemotron3_5_asr.modeling_nemotron_asr_streaming import (
    NemotronAsrStreamingEncoder,
)

AUDIO_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=[
            pytest.mark.accelerator,
            pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA"),
        ],
    ),
]
MEL_BINS = 16
HIDDEN_SIZE = 32
OUTPUT_SIZE = 8
NEMO_ENCODER = {
    "d_model": HIDDEN_SIZE,
    "n_layers": 2,
    "n_heads": 2,
    "ff_expansion_factor": 2,
    "use_bias": False,
    "conv_kernel_size": 9,
    "subsampling_factor": 8,
    "subsampling_conv_channels": 4,
    "feat_in": MEL_BINS,
    "pos_emb_max_len": 5000,
    "self_attention_model": "rel_pos",
    "att_context_style": "chunked_limited",
    "subsampling": "dw_striding",
    "causal_downsampling": True,
    "conv_norm_type": "layer_norm",
    "conv_context_size": "causal",
    "untie_biases": True,
    "xscaling": False,
}


def nemo_name(name: str) -> str:
    for nemo_prefix, prefix in NEMO_PREFIX_RENAMES:
        if name.startswith(prefix):
            return nemo_prefix + name.removeprefix(prefix)
        else:
            pass
    for nemo_part, part in NEMO_LAYER_RENAMES:
        name = name.replace(part, nemo_part)
    return name


@pytest.fixture(scope="module")
def bundle_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny random bundle in the exported layout: NeMo parameter names, 160 ms chunks with one frame of lookahead."""
    torch.manual_seed(0)
    audio_dir = tmp_path_factory.mktemp("nextick") / "audio"
    audio_dir.mkdir()
    att_context_size = [56, 1]
    encoder = NemotronAsrStreamingEncoder(
        nemo_encoder_config(NEMO_ENCODER, att_context_size)
    )
    save_file(
        {
            nemo_name(name): tensor.contiguous()
            for name, tensor in encoder.state_dict().items()
        },
        audio_dir / "nemo_encoder.safetensors",
    )
    projector = torch.nn.Sequential(
        torch.nn.LayerNorm(HIDDEN_SIZE),
        torch.nn.Linear(HIDDEN_SIZE, OUTPUT_SIZE),
        torch.nn.GELU(),
        torch.nn.Linear(OUTPUT_SIZE, OUTPUT_SIZE),
    )
    save_file(
        {
            name: tensor.to(torch.bfloat16).contiguous()
            for name, tensor in projector.state_dict().items()
        },
        audio_dir / "projector.safetensors",
    )
    save_file(
        {
            "filterbank": torch.rand(1, MEL_BINS, 257),
            "window": torch.hann_window(400, periodic=False),
        },
        audio_dir / "frontend.safetensors",
    )
    meta = {
        "chunk_ms": 160,
        "encoder_dtype": "float32",
        "projector": "mlp",
        "att_context_size": att_context_size,
        "streaming_cfg": {"chunk_size": [9, 16], "valid_out_len": 2},
        "frontend": {
            "preemph": 0.97,
            "n_fft": 512,
            "hop_length": 160,
            "win_length": 400,
            "log_zero_guard_value": 2**-24,
        },
        "nemo_encoder": NEMO_ENCODER,
    }
    (audio_dir / "audio.json").write_text(json.dumps(meta))
    return audio_dir.parent


@pytest.fixture(scope="module")
def audio_encoder(bundle_dir: Path) -> NexTickAudioEncoder:
    return NexTickAudioEncoder(bundle_dir / "audio")


def stream_frames(
    frontend: NexTickAudioFrontend, audio: torch.Tensor, piece_samples: list[int]
) -> torch.Tensor:
    stream = frontend.open()
    frames = []
    start = 0
    for samples in piece_samples:
        frontend.push(stream, audio[start : start + samples])
        frames.append(frontend.encode([stream])[0])
        start += samples
    frontend.finish(stream)
    frames.append(frontend.encode([stream])[0])
    frontend.close(stream)
    return torch.cat(frames)


def streaming_frame_count(samples: int) -> int:
    """Frames NeMo's cache-aware streaming emits at 160 ms chunks, end-of-stream flush included."""
    mel_frames = samples // 160 + 1
    if mel_frames < 9:
        return 1 + -(-(mel_frames - 1) // 8)
    else:
        full_chunks, remaining = 1 + (mel_frames - 9) // 16, (mel_frames - 9) % 16
        return 2 * full_chunks + (-(-remaining // 8) if remaining >= 8 else 0)


@pytest.mark.parametrize("samples", [3_000, 12_345, 20_000, 21_600, 52_801])
def test_streamed_frames_do_not_depend_on_how_audio_arrives(
    audio_encoder: NexTickAudioEncoder, samples: int
) -> None:
    """A decision's frames depend on the audio only, not on the pieces it arrived in, and match NeMo's count."""
    frontend = NexTickAudioFrontend(audio_encoder, capacity_sessions=2)
    generator = torch.Generator().manual_seed(samples)
    audio = 0.1 * torch.randn(samples, generator=generator)
    tick_pieces = [2_560] * (samples // 2_560) + (
        [samples % 2_560] if samples % 2_560 else []
    )
    uneven_pieces, remaining = [], samples
    for piece in [300, 7_001, 1_234, 9_999, 257]:
        if remaining > piece:
            uneven_pieces.append(piece)
            remaining -= piece
        else:
            pass
    uneven_pieces.append(remaining)
    by_tick = stream_frames(frontend, audio, tick_pieces)
    by_uneven = stream_frames(frontend, audio, uneven_pieces)
    assert by_tick.shape == (streaming_frame_count(samples), OUTPUT_SIZE)
    torch.testing.assert_close(by_uneven, by_tick)


def test_streamed_log_mel_equals_the_whole_recording(
    audio_encoder: NexTickAudioEncoder,
) -> None:
    """Pieces give the log-mel frames of a centered, reflection-padded STFT over the whole pre-emphasized recording."""
    frontend = NexTickAudioFrontend(audio_encoder, capacity_sessions=1)
    audio = 0.1 * torch.randn(9_001, generator=torch.Generator().manual_seed(1))
    stream = frontend.open()
    for start in range(0, len(audio), 700):
        frontend.push(stream, audio[start : start + 700])
    frontend.finish(stream)
    emphasized = torch.cat((audio[:1], audio[1:] - 0.97 * audio[:-1]))
    spectrum = torch.stft(
        emphasized[None],
        n_fft=512,
        hop_length=160,
        win_length=400,
        window=audio_encoder.stft_window,
        center=True,
        pad_mode="reflect",
        return_complex=True,
    )
    whole = torch.log(audio_encoder.mel_filterbank @ spectrum.abs().pow(2) + 2**-24)[
        0
    ].T
    torch.testing.assert_close(stream.pending_mel_frames, whole, rtol=1e-4, atol=1e-4)


def test_batched_streams_match_streams_alone(
    audio_encoder: NexTickAudioEncoder,
) -> None:
    """Sessions encoded together, at different progress, get their own frames: no state leaks across pool slots."""
    frontend = NexTickAudioFrontend(audio_encoder, capacity_sessions=3)
    generator = torch.Generator().manual_seed(2)
    audios = [0.1 * torch.randn(16_000, generator=generator) for _ in range(2)]
    alone = [stream_frames(frontend, audio, [2_560] * 6 + [640]) for audio in audios]
    streams = [frontend.open(), frontend.open()]
    together: list[list[torch.Tensor]] = [[], []]
    # The second session starts two ticks late, so first and later chunks share a call.
    for tick in range(9):
        active = [row for row in (0, 1) if 0 <= tick - 2 * row < 7]
        for row in active:
            start = (tick - 2 * row) * 2_560
            frontend.push(streams[row], audios[row][start : start + 2_560])
            if start + 2_560 >= 16_000:
                frontend.finish(streams[row])
            else:
                pass
        for row, frames in zip(
            active, frontend.encode([streams[row] for row in active]), strict=True
        ):
            together[row].append(frames)
    for row in (0, 1):
        torch.testing.assert_close(torch.cat(together[row]), alone[row])


@pytest.mark.parametrize("device", AUDIO_DEVICES)
def test_push_batch_matches_individual_pushes(bundle_dir: Path, device: str) -> None:
    """Two steady groups, a new stream and a different window alignment share one push."""
    prefix_lengths = [2_560, 0, 1_600, 2_561, 2_560, 2_560]
    chunk_lengths = [2_560, 2_560, 2_560, 2_560, 700, 700]
    frontend = NexTickAudioFrontend(
        NexTickAudioEncoder(bundle_dir / "audio").to(device),
        capacity_sessions=2 * len(prefix_lengths),
    )
    generator = torch.Generator().manual_seed(3)
    batched = [frontend.open() for _ in prefix_lengths]
    individual = [frontend.open() for _ in prefix_lengths]
    for length, stream, reference in zip(
        prefix_lengths, batched, individual, strict=True
    ):
        if length:
            prefix = 0.1 * torch.randn(length, generator=generator)
            frontend.push(stream, prefix)
            frontend.push(reference, prefix)
        else:
            pass
    frontend.encode(batched + individual)
    chunks = [
        0.1 * torch.randn(length, generator=generator) for length in chunk_lengths
    ]
    with patch.object(torch, "stft", wraps=torch.stft) as stft:
        frontend.push_batch(batched, chunks)
    assert sorted(call.args[0].shape[0] for call in stft.call_args_list) == [1, 1, 2, 2]

    for stream, reference, samples in zip(batched, individual, chunks, strict=True):
        frontend.push(reference, samples)
        assert stream.received_samples == reference.received_samples
        assert stream.sample_offset == reference.sample_offset
        assert stream.emitted_mel_frames == reference.emitted_mel_frames
        torch.testing.assert_close(stream.previous_sample, reference.previous_sample)
        torch.testing.assert_close(stream.padded_samples, reference.padded_samples)
        # Batched cuBLAS mel products differed by up to 8.01e-5 on A100.
        torch.testing.assert_close(
            stream.pending_mel_frames,
            reference.pending_mel_frames,
            rtol=1e-4,
            atol=1e-4,
        )
    # The two rows share compact sample tails but have different pending frame counts.
    tail = batched[2].padded_samples
    assert tail.untyped_storage().nbytes() == 2 * tail.nbytes
    pending = batched[2].pending_mel_frames
    assert pending.untyped_storage().nbytes() == pending.nbytes
    torch.testing.assert_close(frontend.encode(batched), frontend.encode(individual))
    for stream in batched + individual:
        frontend.finish(stream)
    torch.testing.assert_close(frontend.encode(batched), frontend.encode(individual))


@pytest.mark.parametrize("device", AUDIO_DEVICES)
def test_first_and_steady_push_share_one_stft(bundle_dir: Path, device: str) -> None:
    frontend = NexTickAudioFrontend(
        NexTickAudioEncoder(bundle_dir / "audio").to(device), capacity_sessions=4
    )
    batched = [frontend.open(), frontend.open()]
    individual = [frontend.open(), frontend.open()]
    generator = torch.Generator().manual_seed(5)
    for _ in range(2):
        chunks = [0.1 * torch.randn(2_560, generator=generator) for _ in batched]
        with patch.object(torch, "stft", wraps=torch.stft) as stft:
            frontend.push_batch(batched, chunks)
        stft.assert_called_once()
        assert stft.call_args.args[0].shape[0] == len(batched)
        for stream, reference, chunk in zip(batched, individual, chunks, strict=True):
            frontend.push(reference, chunk)
            torch.testing.assert_close(
                stream.pending_mel_frames,
                reference.pending_mel_frames,
                rtol=1e-4,
                atol=1e-4,
            )
            torch.testing.assert_close(stream.padded_samples, reference.padded_samples)
            torch.testing.assert_close(
                stream.previous_sample, reference.previous_sample
            )
            assert stream.previous_sample is not None
            for tensor in (
                stream.previous_sample,
                stream.padded_samples,
                stream.pending_mel_frames,
            ):
                assert tensor.untyped_storage().nbytes() == len(batched) * tensor.nbytes
        # Batched and single cuBLAS products on CUDA differed by one bf16 ULP (0.00390625).
        torch.testing.assert_close(
            frontend.encode(batched), frontend.encode(individual), rtol=1e-2, atol=1e-2
        )


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA graphs")
def test_first_chunk_graph_matches_eager(bundle_dir: Path) -> None:
    encoder = NexTickAudioEncoder(bundle_dir / "audio").to("cuda")
    backend = current_platform.get_device_graph_backend(encoder.mel_filterbank.device)
    assert backend is not None
    graphed = NexTickAudioFrontend(encoder, 2, backend, (2,))
    eager = NexTickAudioFrontend(encoder, 2)
    streams = [graphed.open(), graphed.open()]
    references = [eager.open(), eager.open()]
    generator = torch.Generator().manual_seed(6)
    for captures in (graphed.captured_first_batches, graphed.captured_batches):
        chunks = [torch.randn(2_560, generator=generator) for _ in streams]
        graphed.push_batch(streams, chunks)
        eager.push_batch(references, chunks)
        with patch.object(captures[2], "graph", wraps=captures[2].graph) as graph:
            actual = graphed.encode(streams)
        graph.replay.assert_called_once()
        torch.testing.assert_close(actual, eager.encode(references))
        for stream, reference in zip(streams, references, strict=True):
            torch.testing.assert_close(stream.encoder_frames, reference.encoder_frames)
            assert stream.slot.seen_frames == reference.slot.seen_frames


def test_push_batch_rejects_invalid_input_before_advancing_streams(
    audio_encoder: NexTickAudioEncoder,
) -> None:
    frontend = NexTickAudioFrontend(audio_encoder, capacity_sessions=2)
    first, second = frontend.open(), frontend.open()
    samples = torch.zeros(2_560)
    with pytest.raises(ValueError, match="one sample chunk per stream"):
        frontend.push_batch([first, second], [samples])
    for invalid in (torch.empty(0), torch.zeros(1, 2_560)):
        with pytest.raises(ValueError, match="nonempty 1-D"):
            frontend.push_batch([first, second], [samples, invalid])
    frontend.push(second, samples)
    frontend.finish(second)
    with pytest.raises(ValueError, match="before finish"):
        frontend.push_batch([first, second], [samples, samples])
    assert first.received_samples == 0


@pytest.mark.parametrize("device", AUDIO_DEVICES)
def test_serving_keeps_frame_counts_without_encoder_history(
    bundle_dir: Path, device: str
) -> None:
    """Dropping the encoder history preserves projected frames through the final partial chunk."""
    encoder = NexTickAudioEncoder(bundle_dir / "audio").to(device)
    if device == "cuda":
        backend = current_platform.get_device_graph_backend(
            encoder.mel_filterbank.device
        )
        assert backend is not None
    else:
        backend = None
    recording = NexTickAudioFrontend(encoder, 1, backend, (1,))
    serving = NexTickAudioFrontend(
        encoder, 1, backend, (1,), record_encoder_frames=False
    )
    reference, stream = recording.open(), serving.open()
    samples = torch.randn(5_120, generator=torch.Generator().manual_seed(4))
    for frontend, session in ((recording, reference), (serving, stream)):
        frontend.push(session, samples)
        frontend.finish(session)
    expected = recording.encode([reference])[0]
    actual = serving.encode([stream])[0]
    torch.testing.assert_close(actual, expected)
    assert torch.cat(reference.encoder_frames).shape[0] == expected.shape[0]
    assert stream.encoder_frames == []
    assert stream.slot.seen_frames == reference.slot.seen_frames == actual.shape[0]


def audio_append(
    identity: SessionIdentity, sequence: int, pcm: bytes, *, eos: bool = False
) -> SessionAppend:
    emitted: list[TimedChunk] = []
    return SessionAppend(
        chunk=TimedChunk(
            modality="audio",
            format="pcm16",
            t_start_ms=sequence * 160.0,
            duration_ms=160.0 if pcm else 0.0,
            seq=sequence,
            payload=pcm,
            eos=eos,
        ),
        payload=StagePayload(
            request_id=f"{identity.id}-{sequence}",
            request=OmniRequest(inputs=None),
            data={},
        ),
        context=SessionContext(
            session_identity=identity, cancelled=threading.Event(), emit=emitted.append
        ),
    )


def perception_scheduler(
    bundle_dir: Path, device: str, gather_window_ms: float
) -> NexTickPerceptionScheduler:
    with patch.object(NexTickBundle, "load") as load_bundle:
        load_bundle.return_value.speech_onsets = SpeechOnsetRule(
            frame_seconds=0.08, speech_dbfs=-40.0, speech_frames=2
        )
        return create_perception(
            str(bundle_dir),
            max_open_sessions=2,
            graph_batch_sizes=[1, 2] if device == "cuda" else [],
            gather_window_ms=gather_window_ms,
            device=device,
        )


@pytest.mark.parametrize("device", AUDIO_DEVICES)
def test_perception_warmup_and_local_frame_delivery(
    bundle_dir: Path, device: str
) -> None:
    """Warmup must leave all session slots reusable and appends must keep frames on device."""
    scheduler = perception_scheduler(bundle_dir, device, gather_window_ms=0.0)
    hooks = scheduler.session_hooks
    assert isinstance(hooks, NexTickPerceptionHooks)
    frontend = hooks.frontend
    with patch.object(frontend, "encode", side_effect=RuntimeError("warmup failed")):
        with pytest.raises(RuntimeError, match="warmup failed"):
            scheduler.warm_up_serving_thread()
    assert len(frontend.pool.active_slots) == 1
    with patch.object(frontend, "close", wraps=frontend.close) as close:
        scheduler.warm_up_serving_thread()
    close.assert_called_once()
    warmed = close.call_args.args[0]
    assert warmed.encoded_chunks == 3 and warmed.is_finished
    assert len(frontend.pool.active_slots) == 1

    first, second = SessionIdentity("first"), SessionIdentity("second")
    for identity in (first, second):
        hooks.open(identity, OmniRequest(inputs=None))
    silence = bytes(2_560 * 2)
    speech = b"\x00\x40" * 2_560
    with pytest.raises(ValueError, match="whole PCM16 samples"):
        hooks.append_batch(
            [audio_append(first, 0, silence), audio_append(second, 0, b"x")]
        )
    assert hooks.streams[first].received_samples == 0

    with patch.object(
        torch.Tensor, "cpu", side_effect=AssertionError("Unexpected host copy")
    ):
        payloads = hooks.append_batch(
            [audio_append(first, 0, silence), audio_append(second, 0, speech)]
        )
        with patch.object(torch, "stft", wraps=torch.stft) as stft:
            hooks.append_batch(
                [audio_append(first, 1, speech), audio_append(second, 1, silence)]
            )
        stft.assert_called_once()
        final = hooks.append_batch(
            [
                audio_append(first, 2, b"", eos=True),
                audio_append(second, 2, speech, eos=True),
            ]
        )
    for payload, is_speech in zip(payloads, (False, True), strict=True):
        assert payload.data["frames"].device == frontend.device
        assert payload.data["frames"].shape == (2, OUTPUT_SIZE)
        assert payload.data["speech_flags"] == [is_speech, is_speech]
        assert payload.data["unit_end_seconds"] == pytest.approx(0.16)
        assert not payload.data["is_last"]
    assert final[0].data["speech_flags"] == []
    assert final[0].data["unit_end_seconds"] == pytest.approx(0.32)
    assert final[1].data["unit_end_seconds"] == pytest.approx(0.48)
    for identity, payload in zip((first, second), final, strict=True):
        assert payload.data["is_last"]
        assert hooks.streams[identity].encoder_frames == []
        hooks.close(identity)
    assert len(frontend.pool.active_slots) == 1


def test_queued_arrival_still_gathers_next_peer(bundle_dir: Path) -> None:
    """One arrival during encoding used to suppress the next gather window."""
    scheduler = perception_scheduler(bundle_dir, "cpu", gather_window_ms=25.0)
    first, second = SessionIdentity("first"), SessionIdentity("second")

    def message(request_id: str, operation: SessionOperation) -> IncomingMessage:
        request = OmniRequest(
            None, metadata={SESSION_METADATA_KEY: operation.to_dict()}
        )
        return IncomingMessage(
            request_id, "new_request", StagePayload(request_id, request, {})
        )

    stages = ("perception", "thinker")
    for identity in (first, second):
        scheduler.inbox.put(
            message(f"open-{identity.id}", SessionOperation("open", identity, stages))
        )
        scheduler.compute(scheduler.inbox.get_nowait().data)
    pcm = bytes(2_560 * 2)
    chunk = audio_append(first, 0, pcm).chunk
    scheduler.inbox.put(
        message("first-0", SessionOperation("append", first, stages, chunk))
    )
    batch = [scheduler.inbox.get_nowait()]
    scheduler.inbox.put(
        message("second-0", SessionOperation("append", second, stages, chunk))
    )
    with closing(asyncio.new_event_loop()) as loop:
        scheduler.run_batch(batch, loop)
    assert scheduler.outbox.get_nowait().type == "result"
    assert not scheduler.is_backlogged
    queued = scheduler.inbox.get_nowait()
    peer = message(
        "first-1",
        SessionOperation("append", first, stages, audio_append(first, 1, pcm).chunk),
    )
    scheduler.register_operation(peer)
    with (
        patch.object(time, "monotonic", return_value=1.0),
        patch.object(scheduler.inbox, "get_nowait", side_effect=queue.Empty),
        patch.object(scheduler.inbox, "get", return_value=peer) as wait,
    ):
        assert scheduler.collect_batch(queued) == [queued, peer]
    wait.assert_called_once_with(timeout=pytest.approx(0.025))
    scheduler.release_sessions_on_scheduler_stop()


def test_pipeline_load_order_and_audio_route(tmp_path: Path) -> None:
    config = NexTickPipelineConfig(model_path=str(tmp_path))
    assert config.encoder_gather_window_ms == 25.0
    assert config.stage_factory_kwargs("perception")["gather_window_ms"] == 25.0
    assert config.fixed_window_ms is None
    assert config.stage_factory_kwargs("thinker")["fixed_window_seconds"] is None
    fixed = NexTickPipelineConfig(model_path=str(tmp_path), fixed_window_ms=160.0)
    thinker_kwargs = fixed.stage_factory_kwargs("thinker")
    assert thinker_kwargs["fixed_window_seconds"] == pytest.approx(0.16)
    assert config.resolved_entry_stage == "perception"
    assert config.session_route() == ["perception", "thinker"]
    assert config.process_local_edges() == frozenset({("perception", "thinker")})
    assert [(stage.name, stage.process, stage.gpu) for stage in config.stages] == [
        ("thinker", "pipeline", 0),
        ("perception", "pipeline", 0),
    ]
    _, stages = compile_logical_processes(config)
    placement = build_stage_placement_plan(config, stages_cfg=stages)
    topology = build_process_topology_plan(config, placement, stages_cfg=stages)
    (group,) = topology.groups
    assert group.stage_names == ("thinker", "perception")
    assert group.gpu_id == 0
    by_name = {stage.name: stage for stage in stages}
    assert resolve_same_process_targets(by_name["perception"], by_name, topology) == {
        "thinker"
    }

    config.stage_named("perception").process = "separate"
    with pytest.raises(ValueError, match="share a process"):
        compile_logical_processes(config)
