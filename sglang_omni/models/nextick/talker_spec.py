# SPDX-License-Identifier: Apache-2.0
"""Attach a user-audio Talker and MiniCPM-o token2wav assets to an exported NexTick bundle."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import yaml
from safetensors import safe_open

TALKER_SPEC_FILENAME = "talker.json"
TALKER_WEIGHTS_FILENAME = "talker.safetensors"
SHARED_TEXT_VOCAB = 151_665
MINICPMO_TURN_EOS_ID = 151_717
S3_CODES_PER_SECOND = 25
OUTPUT_SAMPLE_RATE = 24_000
USER_AUDIO_PROJECTOR = "tts.projector_semantic.linear1.weight"


@dataclass(kw_only=True)
class NexTickTalkerSpec:
    """Checkpoint dimensions, text mapping, conditioning and S3 sampling policy."""

    weights: str = TALKER_WEIGHTS_FILENAME
    condition: str = "user_audio"
    user_audio_mode: Literal["aut", "none"] = "aut"
    aut_path: str | None = None
    user_audio_chunks: int = 8
    condition_dim: int = 2048
    shared_text_vocab: int = SHARED_TEXT_VOCAB
    turn_eos_id: int = MINICPMO_TURN_EOS_ID
    audio_slot_id: int = 151_698
    audio_bos_id: int = 151_687
    audio_eos_id: int = 6561
    hidden_size: int = 768
    intermediate_size: int = 3072
    num_hidden_layers: int = 20
    num_attention_heads: int = 12
    num_key_value_heads: int = 12
    max_position_embeddings: int = 4096
    num_audio_tokens: int = 6562
    num_text_tokens: int = 152_064
    normalize_projected_hidden: bool = True
    temperature: float = 0.8
    repetition_penalty: float = 1.05
    repetition_window: int = 16
    max_codes_per_unit: int = 100
    max_codes_final_unit: int = 1000
    codes_per_second: int = S3_CODES_PER_SECOND
    output_sample_rate: int = OUTPUT_SAMPLE_RATE
    prompt_wav: str = "HT_ref_audio.wav"
    source_weights: str = ""
    token2wav_source: str = ""

    def validate(self) -> None:
        if self.condition != "user_audio":
            raise ValueError("NexTick needs a Talker trained with condition=user_audio")
        elif self.user_audio_mode not in ("aut", "none"):
            raise ValueError("user_audio_mode must be aut or none")
        elif self.user_audio_chunks < 0 or (
            self.user_audio_mode == "aut" and not self.user_audio_chunks
        ):
            raise ValueError("aut mode requires a positive user_audio_chunks history")
        elif (
            min(
                self.condition_dim,
                self.hidden_size,
                self.intermediate_size,
                self.num_hidden_layers,
                self.num_attention_heads,
                self.num_key_value_heads,
            )
            <= 0
        ):
            raise ValueError("Talker dimensions must be positive")
        elif (
            self.hidden_size % (2 * self.num_attention_heads)
            or self.num_attention_heads % self.num_key_value_heads
        ):
            raise ValueError(
                "Talker needs even rotary head width and evenly grouped KV heads"
            )
        elif not 0 < self.shared_text_vocab <= self.num_text_tokens or any(
            not 0 <= token < self.num_text_tokens
            for token in (self.audio_slot_id, self.audio_bos_id, self.turn_eos_id)
        ):
            raise ValueError("Talker text IDs exceed the embedding table")
        elif self.audio_eos_id != self.num_audio_tokens - 1 or self.audio_eos_id < 1:
            raise ValueError("audio_eos_id must be the last audio token")
        elif (
            min(
                self.max_codes_per_unit,
                self.max_codes_final_unit,
                self.repetition_window,
            )
            < 1
        ):
            raise ValueError("Code caps and repetition_window must be positive")
        elif self.max_position_embeddings < 2 + max(
            self.max_codes_per_unit, self.max_codes_final_unit
        ):
            raise ValueError("Talker unit exceeds max_position_embeddings")
        elif any(
            not math.isfinite(value) or value <= 0
            for value in (self.temperature, self.repetition_penalty)
        ):
            raise ValueError("Invalid Talker temperature or repetition penalty")
        elif (
            self.output_sample_rate != OUTPUT_SAMPLE_RATE
            or self.codes_per_second != S3_CODES_PER_SECOND
        ):
            raise ValueError(
                "MiniCPM-o token2wav requires 25 Hz S3 codes and 24 kHz PCM"
            )
        else:
            pass

    def save(self, model_dir: str | Path) -> Path:
        self.validate()
        path = Path(model_dir) / TALKER_SPEC_FILENAME
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, model_dir: str | Path) -> NexTickTalkerSpec:
        path = Path(model_dir) / TALKER_SPEC_FILENAME
        spec = cls(**json.loads(path.read_text(encoding="utf-8")))
        spec.validate()
        return spec


def build_talker_spec(
    talker_weights: Path,
    talker_model_dir: Path,
    talker_config: Path | None = None,
    *,
    aut_path: str | Path | None = None,
    user_audio_mode: Literal["aut", "none"] = "aut",
) -> NexTickTalkerSpec:
    """Read the decoder architecture and inspect the checkpoint without loading its tensors."""
    tts = json.loads((talker_model_dir / "config.json").read_text(encoding="utf-8"))[
        "tts_config"
    ]
    with safe_open(talker_weights, framework="pt") as checkpoint:
        metadata = checkpoint.metadata() or {}
        if USER_AUDIO_PROJECTOR not in checkpoint.keys():
            raise ValueError(f"{talker_weights} has no {USER_AUDIO_PROJECTOR}")
        else:
            dimensions = checkpoint.get_slice(USER_AUDIO_PROJECTOR).get_shape()
    if len(dimensions) != 2 or dimensions[0] != tts["hidden_size"]:
        raise ValueError(f"Unexpected Talker projector shape {dimensions}")
    else:
        pass
    spec = NexTickTalkerSpec(
        user_audio_mode=user_audio_mode,
        condition_dim=dimensions[1],
        audio_bos_id=tts["audio_bos_token_id"],
        hidden_size=tts["hidden_size"],
        intermediate_size=tts["intermediate_size"],
        num_hidden_layers=tts["num_hidden_layers"],
        num_attention_heads=tts["num_attention_heads"],
        num_key_value_heads=tts["num_key_value_heads"],
        max_position_embeddings=tts["max_position_embeddings"],
        num_audio_tokens=tts["num_audio_tokens"],
        audio_eos_id=tts["num_audio_tokens"] - 1,
        num_text_tokens=tts["num_text_tokens"],
        normalize_projected_hidden=tts["normalize_projected_hidden"],
        source_weights=str(talker_weights.resolve()),
        token2wav_source=str((talker_model_dir / "assets" / "token2wav").resolve()),
    )
    if talker_config is not None:
        config = yaml.safe_load(talker_config.read_text(encoding="utf-8"))
        settings = config["talker"]
        spec.condition = settings.get("condition", spec.condition)
        spec.user_audio_chunks = int(
            settings.get("user_audio_seconds", spec.user_audio_chunks)
        )
        spec.audio_slot_id = int(settings.get("audio_slot_id", spec.audio_slot_id))
        spec.audio_bos_id = int(settings.get("audio_bos_id", spec.audio_bos_id))
        spec.audio_eos_id = int(settings.get("audio_eos_id", spec.audio_eos_id))
        spec.max_codes_per_unit = int(
            settings.get("max_codes_per_unit", spec.max_codes_per_unit)
        )
        spec.max_codes_final_unit = int(
            settings.get("max_codes_final_unit", spec.max_codes_final_unit)
        )
        aut_path = aut_path or config.get("model", {}).get("pretrained_aut")
    else:
        pass
    spec.aut_path = str(Path(aut_path).expanduser().resolve()) if aut_path else None
    if metadata.get("condition", spec.condition) != spec.condition:
        raise ValueError(f"{talker_weights} condition disagrees with the Talker config")
    else:
        spec.validate()
        return spec


def attach_talker_to_bundle(
    bundle_dir: Path,
    talker_weights: Path,
    talker_model_dir: Path,
    talker_config: Path | None = None,
    *,
    aut_path: str | Path | None = None,
    user_audio_mode: Literal["aut", "none"] = "aut",
    symlink_weights: bool = False,
) -> NexTickTalkerSpec:
    """Install assets without ever writing through a previous checkpoint symlink."""
    if not (bundle_dir / "nextick.json").is_file():
        raise FileNotFoundError(f"Missing NexTick bundle at {bundle_dir}")
    else:
        spec = build_talker_spec(
            talker_weights,
            talker_model_dir,
            talker_config,
            aut_path=aut_path,
            user_audio_mode=user_audio_mode,
        )
    source = Path(spec.token2wav_source)
    prompt = talker_model_dir / "assets" / spec.prompt_wav
    assets = bundle_dir / "assets"
    vocoder = assets / "token2wav"
    if not source.is_dir() or not prompt.is_file():
        raise FileNotFoundError(f"Speech requires both {source} and {prompt}")
    elif (
        symlink_weights
        and talker_weights.resolve() == bundle_dir.resolve() / spec.weights
    ):
        raise ValueError(
            "Cannot replace the Talker checkpoint with a symlink to itself"
        )
    elif assets.is_symlink() or (vocoder.exists() and not vocoder.is_symlink()):
        raise FileExistsError(f"Refusing to overwrite existing assets in {assets}")
    else:
        assets.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=bundle_dir) as staging_dir:
        staging = Path(staging_dir)
        weights = staging / spec.weights
        if symlink_weights:
            weights.symlink_to(talker_weights.resolve())
        else:
            shutil.copyfile(talker_weights, weights)
        (staging / "token2wav").symlink_to(source, target_is_directory=True)
        shutil.copyfile(prompt, staging / spec.prompt_wav)
        manifest = spec.save(staging)
        weights.replace(bundle_dir / spec.weights)
        (staging / "token2wav").replace(vocoder)
        (staging / spec.prompt_wav).replace(assets / spec.prompt_wav)
        manifest.replace(bundle_dir / TALKER_SPEC_FILENAME)
    return spec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--talker-weights", type=Path, required=True)
    parser.add_argument("--talker-model-dir", type=Path, required=True)
    parser.add_argument("--talker-config", type=Path)
    parser.add_argument(
        "--aut-path",
        type=Path,
        help="Qwen3-ASR directory, also configurable at serving time",
    )
    parser.add_argument("--user-audio-mode", choices=("aut", "none"), default="aut")
    parser.add_argument("--symlink-weights", action="store_true")
    options = parser.parse_args()
    spec = attach_talker_to_bundle(**vars(options))
    print(
        f"Attached {spec.weights} and token2wav to {options.bundle_dir} ({spec.user_audio_mode})"
    )


if __name__ == "__main__":
    main()
else:
    pass
