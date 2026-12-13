# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from sglang_omni.models.nextick.audio import (
    NEMO_LAYER_RENAMES,
    NEMO_PREFIX_RENAMES,
    NexTickAudioEncoder,
    NexTickAudioFrontend,
    nemo_encoder_config,
)
from sglang_omni.vendor.nemotron3_5_asr.modeling_nemotron_asr_streaming import (
    NemotronAsrStreamingEncoder,
)

SAMPLE_RATE = 16_000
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
def audio_encoder(tmp_path_factory: pytest.TempPathFactory) -> NexTickAudioEncoder:
    """A tiny random bundle in the exported layout: NeMo parameter names, 160 ms chunks with one frame of lookahead."""
    torch.manual_seed(0)
    audio_dir: Path = tmp_path_factory.mktemp("audio")
    att_context_size = [56, 1]
    encoder = NemotronAsrStreamingEncoder(nemo_encoder_config(NEMO_ENCODER, att_context_size))
    save_file({nemo_name(name): tensor.contiguous() for name, tensor in encoder.state_dict().items()}, audio_dir / "nemo_encoder.safetensors")
    projector = torch.nn.Sequential(
        torch.nn.LayerNorm(HIDDEN_SIZE), torch.nn.Linear(HIDDEN_SIZE, OUTPUT_SIZE), torch.nn.GELU(), torch.nn.Linear(OUTPUT_SIZE, OUTPUT_SIZE)
    )
    save_file({name: tensor.to(torch.bfloat16).contiguous() for name, tensor in projector.state_dict().items()}, audio_dir / "projector.safetensors")
    save_file(
        {"filterbank": torch.rand(1, MEL_BINS, 257), "window": torch.hann_window(400, periodic=False)},
        audio_dir / "frontend.safetensors",
    )
    meta = {
        "chunk_ms": 160,
        "encoder_dtype": "float32",
        "projector": "mlp",
        "att_context_size": att_context_size,
        "streaming_cfg": {"chunk_size": [9, 16], "valid_out_len": 2},
        "frontend": {"preemph": 0.97, "n_fft": 512, "hop_length": 160, "win_length": 400, "log_zero_guard_value": 2**-24},
        "nemo_encoder": NEMO_ENCODER,
    }
    (audio_dir / "audio.json").write_text(json.dumps(meta))
    return NexTickAudioEncoder(audio_dir)


def stream_frames(frontend: NexTickAudioFrontend, audio: torch.Tensor, piece_samples: list[int]) -> torch.Tensor:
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
def test_streamed_frames_do_not_depend_on_how_audio_arrives(audio_encoder: NexTickAudioEncoder, samples: int) -> None:
    """A decision's frames depend on the audio only, not on the pieces it arrived in, and match NeMo's count."""
    frontend = NexTickAudioFrontend(audio_encoder, capacity_sessions=2)
    generator = torch.Generator().manual_seed(samples)
    audio = 0.1 * torch.randn(samples, generator=generator)
    tick_pieces = [2_560] * (samples // 2_560) + ([samples % 2_560] if samples % 2_560 else [])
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


def test_streamed_log_mel_equals_the_whole_recording(audio_encoder: NexTickAudioEncoder) -> None:
    """Pieces give the log-mel frames of a centered, reflection-padded STFT over the whole pre-emphasized recording."""
    frontend = NexTickAudioFrontend(audio_encoder, capacity_sessions=1)
    audio = 0.1 * torch.randn(9_001, generator=torch.Generator().manual_seed(1))
    stream = frontend.open()
    for start in range(0, len(audio), 700):
        frontend.push(stream, audio[start : start + 700])
    frontend.finish(stream)
    emphasized = torch.cat((audio[:1], audio[1:] - 0.97 * audio[:-1]))
    spectrum = torch.stft(
        emphasized[None], n_fft=512, hop_length=160, win_length=400, window=audio_encoder.stft_window,
        center=True, pad_mode="reflect", return_complex=True,
    )
    whole = torch.log(audio_encoder.mel_filterbank @ spectrum.abs().pow(2) + 2**-24)[0].T
    torch.testing.assert_close(stream.pending_mel_frames, whole, rtol=1e-4, atol=1e-4)


def test_batched_streams_match_streams_alone(audio_encoder: NexTickAudioEncoder) -> None:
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
        for row, frames in zip(active, frontend.encode([streams[row] for row in active]), strict=True):
            together[row].append(frames)
    for row in (0, 1):
        torch.testing.assert_close(torch.cat(together[row]), alone[row])
