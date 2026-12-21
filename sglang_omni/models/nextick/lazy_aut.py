# SPDX-License-Identifier: Apache-2.0
"""Encode the recent 16 kHz user audio once when a NexTick speaking turn opens."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from safetensors import safe_open
from torch import Tensor, nn
from transformers import WhisperFeatureExtractor
from transformers.activations import ACT2FN

SAMPLE_RATE = 16_000
AUT_WEIGHT_PREFIX = "thinker.audio_tower."


class AuTFeatureExtractor(nn.Module):
    """Whisper log-mel features with a separate count of frames preceding right padding."""

    mel_filters: Tensor
    window: Tensor

    def __init__(self, path: str | Path) -> None:
        super().__init__()
        extractor = WhisperFeatureExtractor.from_pretrained(path, local_files_only=True)
        if extractor.sampling_rate != SAMPLE_RATE or extractor.dither:
            raise ValueError("AuT requires 16 kHz features with dither disabled")
        else:
            self.n_fft: int = extractor.n_fft
            self.hop_length: int = extractor.hop_length
        self.register_buffer("window", torch.hann_window(self.n_fft), persistent=False)
        self.register_buffer(
            "mel_filters",
            torch.from_numpy(np.asarray(extractor.mel_filters)).float(),
            persistent=False,
        )

    def forward(self, signal: Tensor, valid_samples: int) -> tuple[Tensor, int]:
        spectrum = torch.stft(
            signal.float(),
            self.n_fft,
            self.hop_length,
            window=self.window,
            return_complex=True,
        )
        power = spectrum[..., :-1].abs().square()
        log_mel = (self.mel_filters.T @ power).clamp_min(1e-10).log10()
        peak = log_mel.amax(dim=(1, 2), keepdim=True)
        features = (torch.maximum(log_mel, peak - 8.0) + 4.0) / 4.0
        frames = (valid_samples + self.hop_length - 1) // self.hop_length
        return features, min(frames, features.shape[-1])


class LazyAuTEncoder(nn.Module):
    """Frozen Qwen3-ASR audio tower and its two output projections, without the language model."""

    def __init__(
        self,
        aut_path: str | Path,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
        user_audio_chunks: int,
        condition_dim: int,
    ) -> None:
        super().__init__()
        directory = Path(aut_path)
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        audio_config = config["thinker_config"]["audio_config"]
        audio_config.pop("model_type", None)
        audio_config.pop("architectures", None)
        encoder_config = transformers.Qwen3ASREncoderConfig(**audio_config)
        encoder_config._attn_implementation = "sdpa"  # noqa: SLF001  # Transformers requires this leading-underscore field.
        if encoder_config.output_dim != condition_dim:
            raise ValueError(
                f"AuT output width {encoder_config.output_dim} does not match Talker condition_dim {condition_dim}"
            )
        elif user_audio_chunks < 1 or encoder_config.n_window < 1:
            raise ValueError("AuT requires positive history and n_window")
        else:
            self.max_samples: int = SAMPLE_RATE * user_audio_chunks
        self.encoder: transformers.Qwen3ASREncoder = transformers.Qwen3ASREncoder(
            encoder_config
        )
        self.proj1: nn.Linear = nn.Linear(
            encoder_config.d_model, encoder_config.d_model
        )
        self.act: nn.Module = ACT2FN[encoder_config.activation_function]
        self.proj2: nn.Linear = nn.Linear(encoder_config.d_model, condition_dim)
        self.load_tower(directory)
        self.to(device=device, dtype=dtype).eval().requires_grad_(False)
        self.preprocessor: AuTFeatureExtractor = AuTFeatureExtractor(directory).to(
            device
        )
        self.chunk_samples: int = (
            2 * encoder_config.n_window * self.preprocessor.hop_length
        )

    def load_tower(self, directory: Path) -> None:
        index = directory / "model.safetensors.index.json"
        if index.is_file():
            weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            filenames = {
                filename
                for name, filename in weight_map.items()
                if name.startswith(AUT_WEIGHT_PREFIX)
            }
        else:
            filenames = {"model.safetensors"}
        state: dict[str, Tensor] = {}
        for filename in sorted(filenames):
            with safe_open(directory / filename, framework="pt") as checkpoint:
                for key in checkpoint.keys():
                    if key.startswith(AUT_WEIGHT_PREFIX):
                        name = key.removeprefix(AUT_WEIGHT_PREFIX)
                        if not name.startswith(("proj1.", "proj2.")):
                            name = f"encoder.{name}"
                        else:
                            pass
                        state[name] = checkpoint.get_tensor(key)
                    else:
                        pass
        if not state:
            raise ValueError(f"No {AUT_WEIGHT_PREFIX} weights in {directory}")
        else:
            self.load_state_dict(state, strict=True, assign=True)

    @torch.inference_mode()
    def encode_pcm(self, samples_16k: Tensor) -> Tensor:
        """Return all valid packed AuT rows in chronological order, including a partial final second."""
        if samples_16k.ndim != 1 or samples_16k.dtype != torch.float32:
            raise ValueError("AuT expects one-dimensional float32 samples at 16 kHz")
        elif not samples_16k.numel():
            return self.proj2.weight.new_empty((0, self.proj2.out_features))
        else:
            samples = samples_16k[-self.max_samples :].to(self.proj1.weight.device)
        valid_samples = samples.numel()
        padded = F.pad(samples[None], (0, -valid_samples % self.chunk_samples))
        features, frames = self.preprocessor(padded, valid_samples)
        mask = torch.arange(features.shape[-1], device=features.device) < frames
        # Silence has a nonzero log-mel floor. Zero padding must precede the tower's convolutions.
        features = features.masked_fill(~mask, 0.0).to(self.proj1.weight.dtype)
        hidden = self.encoder(
            features, input_features_mask=mask[None]
        ).last_hidden_state
        return self.proj2(self.act(self.proj1(hidden)))

    def warm_up(self) -> None:
        self.encode_pcm(torch.zeros(self.max_samples, dtype=torch.float32))
