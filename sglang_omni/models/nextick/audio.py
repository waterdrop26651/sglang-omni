# SPDX-License-Identifier: Apache-2.0
"""NexTick's audio path: streaming log-mel, the cache-aware Nemotron encoder batched over sessions, and the projector."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from sglang_omni.platforms.device_graph import (
    DeviceGraphBackend,
    DeviceGraphPool,
    ReplayableGraph,
)
from sglang_omni.scheduling.encoder_state_pool import (
    EncoderPoolLayout,
    EncoderStateSlot,
    NemotronEncoderStatePool,
    PooledAttentionCache,
    PooledPaddingCache,
)
from sglang_omni.vendor.nemotron3_5_asr.configuration_nemotron_asr_streaming import (
    NemotronAsrStreamingEncoderConfig,
)
from sglang_omni.vendor.nemotron3_5_asr.modeling_nemotron_asr_streaming import (
    NemotronAsrStreamingEncoder,
    NemotronAsrStreamingEncoderCausalConv1d,
    NemotronAsrStreamingEncoderCausalConv2D,
)

# The exported encoder keeps NeMo's parameter names; the subsampling stack and attention use other names here.
NEMO_PREFIX_RENAMES = (
    ("pre_encode.conv.0.", "subsampling.conv_in."),
    ("pre_encode.conv.2.", "subsampling.layers.0.depthwise_conv."),
    ("pre_encode.conv.3.", "subsampling.layers.0.pointwise_conv."),
    ("pre_encode.conv.5.", "subsampling.layers.1.depthwise_conv."),
    ("pre_encode.conv.6.", "subsampling.layers.1.pointwise_conv."),
    ("pre_encode.out.", "subsampling.linear."),
)
NEMO_LAYER_RENAMES = (
    (".self_attn.linear_q.", ".self_attn.q_proj."),
    (".self_attn.linear_k.", ".self_attn.k_proj."),
    (".self_attn.linear_v.", ".self_attn.v_proj."),
    (".self_attn.linear_out.", ".self_attn.o_proj."),
    (".self_attn.linear_pos.", ".self_attn.relative_k_proj."),
    (".self_attn.pos_bias_u", ".self_attn.bias_u"),
    (".self_attn.pos_bias_v", ".self_attn.bias_v"),
    (".conv.batch_norm.", ".conv.norm."),
)
GRAPH_WARMUP_STEPS = 3
# What the encoder port assumes about the NeMo encoder; anything else is a different architecture.
NEMO_ENCODER_CONTRACT = {
    "self_attention_model": "rel_pos",
    "att_context_style": "chunked_limited",
    "subsampling": "dw_striding",
    "causal_downsampling": True,
    "conv_norm_type": "layer_norm",
    "conv_context_size": "causal",
    "untie_biases": True,
    "xscaling": False,
}


def nemo_encoder_config(
    nemo_encoder: dict[str, object], att_context_size: list[int]
) -> NemotronAsrStreamingEncoderConfig:
    """The encoder config for one fixed attention context, from the NeMo encoder section of audio.json."""
    mismatches = {
        name: nemo_encoder[name]
        for name, value in NEMO_ENCODER_CONTRACT.items()
        if nemo_encoder[name] != value
    }
    if mismatches:
        raise ValueError(f"Unsupported NeMo encoder settings: {mismatches}")
    else:
        pass
    left_frames, right_frames = att_context_size
    hidden_size = int(nemo_encoder["d_model"])
    return NemotronAsrStreamingEncoderConfig(
        hidden_size=hidden_size,
        num_hidden_layers=int(nemo_encoder["n_layers"]),
        num_attention_heads=int(nemo_encoder["n_heads"]),
        intermediate_size=hidden_size * int(nemo_encoder["ff_expansion_factor"]),
        attention_bias=bool(nemo_encoder["use_bias"]),
        convolution_bias=bool(nemo_encoder["use_bias"]),
        conv_kernel_size=int(nemo_encoder["conv_kernel_size"]),
        subsampling_factor=int(nemo_encoder["subsampling_factor"]),
        subsampling_conv_channels=int(nemo_encoder["subsampling_conv_channels"]),
        num_mel_bins=int(nemo_encoder["feat_in"]),
        max_position_embeddings=int(nemo_encoder["pos_emb_max_len"]),
        scale_input=False,
        dropout=0.0,
        dropout_positions=0.0,
        layerdrop=0.0,
        activation_dropout=0.0,
        attention_dropout=0.0,
        sliding_window=left_frames + 1,
        default_num_lookahead_tokens=right_frames,
    )


def rename_nemo_parameter(name: str) -> str:
    for nemo_prefix, prefix in NEMO_PREFIX_RENAMES:
        if name.startswith(nemo_prefix):
            return prefix + name.removeprefix(nemo_prefix)
        else:
            pass
    for nemo_part, part in NEMO_LAYER_RENAMES:
        name = name.replace(nemo_part, part)
    return name


@dataclass(frozen=True, kw_only=True)
class NexTickChunkShape:
    """Log-mel frames per encoder chunk (the first chunk has no left context) and encoder frames per chunk."""

    first_mel_frames: int
    mel_frames: int
    encoder_frames: int
    # A final partial chunk shorter than this emits nothing: the subsampling needs one full stride stack.
    first_min_mel_frames: int
    min_mel_frames: int


@dataclass(frozen=True, kw_only=True)
class NexTickAudioConfig:
    encoder_config: NemotronAsrStreamingEncoderConfig


class NexTickAudioEncoder(nn.Module):
    """The float32 Nemotron encoder and NexTick's projector into the LLM's embedding space."""

    mel_filterbank: torch.Tensor
    stft_window: torch.Tensor

    def __init__(self, audio_dir: Path) -> None:
        super().__init__()
        meta = json.loads((audio_dir / "audio.json").read_text())
        if meta["projector"] != "mlp" or meta["encoder_dtype"] != "float32":
            raise ValueError(
                f"Expected an mlp projector over a float32 encoder, got {meta['projector']}, {meta['encoder_dtype']}"
            )
        else:
            pass
        streaming = meta["streaming_cfg"]
        self.chunk_ms: int = meta["chunk_ms"]
        self.chunk_shape: NexTickChunkShape = NexTickChunkShape(
            first_mel_frames=streaming["chunk_size"][0],
            mel_frames=streaming["chunk_size"][1],
            encoder_frames=streaming["valid_out_len"],
            first_min_mel_frames=1,
            min_mel_frames=int(meta["nemo_encoder"]["subsampling_factor"]),
        )
        encoder_config = nemo_encoder_config(
            meta["nemo_encoder"], meta["att_context_size"]
        )
        encoder_config._attn_implementation = "sdpa"  # noqa: leading-underscore  # The encoder reads this Transformers field.
        # The encoder state pool reads its layout from config.encoder_config, the shape a full ASR model has.
        self.config: NexTickAudioConfig = NexTickAudioConfig(
            encoder_config=encoder_config
        )
        # Built on the meta device: initializing 600M parameters on the CPU only to overwrite them took most of the load.
        with torch.device("meta"):
            self.encoder: NemotronAsrStreamingEncoder = NemotronAsrStreamingEncoder(
                encoder_config
            )
        nemo_state = load_file(audio_dir / "nemo_encoder.safetensors")
        self.encoder.load_state_dict(
            {
                rename_nemo_parameter(name): tensor
                for name, tensor in nemo_state.items()
            },
            strict=True,
            assign=True,
        )
        positions = self.encoder.encode_positions
        positions.inv_freq = positions.compute_default_relative_positional_parameters(
            encoder_config
        )
        hidden_size = encoder_config.hidden_size
        projector_state = load_file(audio_dir / "projector.safetensors")
        output_size = projector_state["3.weight"].shape[0]
        self.projector: nn.Sequential = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, output_size),
            nn.GELU(),
            nn.Linear(output_size, output_size),
        )
        self.projector.load_state_dict(projector_state, strict=True)
        self.projector.to(projector_state["3.weight"].dtype)
        frontend_state = load_file(audio_dir / "frontend.safetensors")
        self.register_buffer(
            "mel_filterbank", frontend_state["filterbank"], persistent=False
        )
        self.register_buffer("stft_window", frontend_state["window"], persistent=False)
        frontend = meta["frontend"]
        self.preemphasis: float = frontend["preemph"]
        self.fft_size: int = frontend["n_fft"]
        self.hop_samples: int = frontend["hop_length"]
        self.window_samples: int = frontend["win_length"]
        self.log_zero_guard: float = frontend["log_zero_guard_value"]
        self.lookahead_frames: int = meta["att_context_size"][1]
        self.eval()

    def project(self, encoder_frames: torch.Tensor) -> torch.Tensor:
        return self.projector(encoder_frames.to(self.projector[0].weight.dtype))


class NexTickPaddingCache(PooledPaddingCache):
    """The pooled convolution cache, plus the zero right padding the subsampling gets on a stream's final partial chunk."""

    def __init__(
        self,
        *,
        pool: NemotronEncoderStatePool,
        slot_ids: torch.Tensor,
        is_first_chunk: bool,
        is_last_chunk: bool,
    ) -> None:
        super().__init__(pool=pool, slot_ids=slot_ids, is_first_chunk=is_first_chunk)
        self.is_last_chunk: bool = is_last_chunk

    def update(
        self,
        hidden_states: torch.Tensor,
        cache_key: str,
        convolution_module: (
            NemotronAsrStreamingEncoderCausalConv1d
            | NemotronAsrStreamingEncoderCausalConv2D
        ),
    ) -> torch.Tensor:
        padded_hidden_states = super().update(
            hidden_states, cache_key, convolution_module
        )
        if self.is_last_chunk and isinstance(
            convolution_module, NemotronAsrStreamingEncoderCausalConv2D
        ):
            return F.pad(
                padded_hidden_states, (0, 0, 0, convolution_module.time_pad[1])
            )
        else:
            return padded_hidden_states


@torch.inference_mode()
def encode_chunks(
    audio_encoder: NexTickAudioEncoder,
    mel_chunks: torch.Tensor,
    slot_ids: torch.Tensor,
    pool: NemotronEncoderStatePool,
    *,
    is_first_chunk: bool,
    is_last_chunk: bool,
) -> torch.Tensor:
    """Float32 encoder frames [sessions, frames, hidden] of equal-shaped log-mel chunks [sessions, mel frames, mel bins]."""
    encoder = audio_encoder.encoder
    padding_cache = NexTickPaddingCache(
        pool=pool,
        slot_ids=slot_ids,
        is_first_chunk=is_first_chunk,
        is_last_chunk=is_last_chunk,
    )
    hidden_states = encoder.subsampling(
        mel_chunks, attention_mask=None, padding_cache=padding_cache
    )
    attention_cache = PooledAttentionCache(pool=pool, slot_ids=slot_ids)
    chunk_frames = hidden_states.shape[1]
    attention_mask = attention_cache.create_mask(
        chunk_frames, audio_encoder.lookahead_frames
    )
    position_embeddings = encoder.encode_positions(
        hidden_states, cached_frames=attention_mask.shape[-1] - chunk_frames
    )
    all_masked_rows = torch.all(~attention_mask, dim=-1)
    for encoder_layer in encoder.layers:
        hidden_states = encoder_layer(
            hidden_states,
            attention_mask=attention_mask,
            all_masked_rows=all_masked_rows,
            position_embeddings=position_embeddings,
            past_key_values=attention_cache,
            padding_cache=padding_cache,
            use_cache=True,
            use_linear_pointwise=True,
        )
    pool.seen_frames.index_add_(0, slot_ids, torch.full_like(slot_ids, chunk_frames))
    return hidden_states


@dataclass(kw_only=True)
class NexTickAudioStream:
    """One session's audio: pre-emphasized samples not yet in a log-mel frame, log-mel frames not yet encoded, its encoder slot."""

    slot: EncoderStateSlot
    # Pre-emphasized, reflection-padded samples from padded index sample_offset on; padded index = sample index + fft_size / 2.
    padded_samples: torch.Tensor
    sample_offset: int = 0
    received_samples: int = 0
    previous_sample: torch.Tensor | None = None
    emitted_mel_frames: int = 0
    # Log-mel frames [frames, mel bins] waiting for a full encoder chunk.
    pending_mel_frames: torch.Tensor
    encoded_chunks: int = 0
    is_finished: bool = False
    is_closed: bool = False
    encoder_frames: list[torch.Tensor] = field(default_factory=list)

    def validate_push(self, samples: torch.Tensor) -> None:
        if self.is_finished or samples.ndim != 1 or not len(samples):
            raise ValueError("push expects nonempty 1-D samples before finish")
        else:
            pass


@dataclass(kw_only=True)
class CapturedChunkBatch:
    mel_chunks: torch.Tensor
    slot_ids: torch.Tensor
    encoder_frames: torch.Tensor
    projected_frames: torch.Tensor
    graph: ReplayableGraph


class NexTickAudioFrontend:
    """Streams sessions' audio into projected frames, batching every session whose next encoder chunk has the same shape."""

    @torch.inference_mode()
    def __init__(
        self,
        audio_encoder: NexTickAudioEncoder,
        capacity_sessions: int,
        graph_backend: DeviceGraphBackend | None = None,
        graph_batch_sizes: tuple[int, ...] = (),
        record_encoder_frames: bool = True,
    ) -> None:
        self.audio_encoder: NexTickAudioEncoder = audio_encoder
        self.record_encoder_frames: bool = record_encoder_frames
        # One extra slot takes the padding rows of a captured batch larger than the sessions it runs.
        self.pool: NemotronEncoderStatePool = NemotronEncoderStatePool(
            EncoderPoolLayout.from_model(audio_encoder), capacity_sessions + 1
        )
        self.padding_slot: EncoderStateSlot = self.pool.acquire()
        self.device: torch.device = audio_encoder.mel_filterbank.device
        self.captured_batches: dict[int, CapturedChunkBatch] = {}
        self.captured_first_batches: dict[int, CapturedChunkBatch] = {}
        if graph_backend is None:
            return
        else:
            pass
        device_module = torch.get_device_module(self.device)
        graph_pool = graph_backend.graph_pool_handle()
        capture_stream = device_module.Stream(device=self.device)
        for batch_size in sorted(graph_batch_sizes, reverse=True):
            self.captured_batches[batch_size] = self.capture_batch(
                batch_size,
                graph_backend,
                graph_pool,
                capture_stream,
                is_first_chunk=False,
            )
            self.captured_first_batches[batch_size] = self.capture_batch(
                batch_size,
                graph_backend,
                graph_pool,
                capture_stream,
                is_first_chunk=True,
            )
        device_module.synchronize(self.device)

    def capture_batch(
        self,
        batch_size: int,
        graph_backend: DeviceGraphBackend,
        graph_pool: DeviceGraphPool,
        capture_stream: torch.Stream,
        *,
        is_first_chunk: bool,
    ) -> CapturedChunkBatch:
        device_module = torch.get_device_module(self.device)
        audio_encoder = self.audio_encoder
        shape = audio_encoder.chunk_shape
        mel_bins = audio_encoder.mel_filterbank.shape[-2]
        mel_frames = shape.first_mel_frames if is_first_chunk else shape.mel_frames
        mel_chunks = torch.zeros(batch_size, mel_frames, mel_bins, device=self.device)
        slot_ids = torch.full(
            (batch_size,), self.padding_slot.slot_id, device=self.device
        )
        capture_stream.wait_stream(device_module.current_stream(self.device))
        with device_module.stream(capture_stream):
            for _ in range(GRAPH_WARMUP_STEPS):
                audio_encoder.project(
                    encode_chunks(
                        audio_encoder,
                        mel_chunks,
                        slot_ids,
                        self.pool,
                        is_first_chunk=is_first_chunk,
                        is_last_chunk=False,
                    )
                )
        device_module.current_stream(self.device).wait_stream(capture_stream)
        device_module.synchronize(self.device)
        with graph_backend.capture(
            pool=graph_pool, stream=capture_stream, thread_local_errors=True
        ) as graph:
            encoder_frames = encode_chunks(
                audio_encoder,
                mel_chunks,
                slot_ids,
                self.pool,
                is_first_chunk=is_first_chunk,
                is_last_chunk=False,
            )
            projected_frames = audio_encoder.project(encoder_frames)
        return CapturedChunkBatch(
            mel_chunks=mel_chunks,
            slot_ids=slot_ids,
            encoder_frames=encoder_frames,
            projected_frames=projected_frames,
            graph=graph,
        )

    def open(self) -> NexTickAudioStream:
        mel_bins = self.audio_encoder.mel_filterbank.shape[-2]
        return NexTickAudioStream(
            slot=self.pool.acquire(),
            padded_samples=torch.empty(0, device=self.device),
            pending_mel_frames=torch.empty(0, mel_bins, device=self.device),
        )

    def close(self, stream: NexTickAudioStream) -> None:
        stream.slot.release()
        stream.is_closed = True

    def log_mel_batch(
        self, padded_samples: torch.Tensor, offset: int, ready_frames: int
    ) -> torch.Tensor:
        """Log-mel frames [streams, frames, mel bins] for equal-length sample windows."""
        audio_encoder = self.audio_encoder
        end = (
            offset
            + (ready_frames - 1) * audio_encoder.hop_samples
            + audio_encoder.fft_size
        )
        spectrum = torch.stft(
            padded_samples[:, offset:end],
            n_fft=audio_encoder.fft_size,
            hop_length=audio_encoder.hop_samples,
            win_length=audio_encoder.window_samples,
            center=False,
            window=audio_encoder.stft_window,
            return_complex=True,
        )
        magnitude = torch.sqrt(torch.view_as_real(spectrum).pow(2).sum(-1))
        mel = torch.matmul(audio_encoder.mel_filterbank, magnitude.pow(2))
        return torch.log(mel + audio_encoder.log_zero_guard).transpose(1, 2)

    def mel_frames(
        self, stream: NexTickAudioStream, available_samples: int
    ) -> torch.Tensor:
        """Every log-mel frame [frames, mel bins] whose window lies within the first available_samples padded samples."""
        audio_encoder = self.audio_encoder
        ready_frames = (
            (available_samples - audio_encoder.fft_size) // audio_encoder.hop_samples
            + 1
            - stream.emitted_mel_frames
        )
        if ready_frames <= 0:
            return stream.pending_mel_frames.new_empty(
                0, stream.pending_mel_frames.shape[1]
            )
        else:
            pass
        offset = (
            stream.emitted_mel_frames * audio_encoder.hop_samples - stream.sample_offset
        )
        frames = self.log_mel_batch(stream.padded_samples[None], offset, ready_frames)[
            0
        ]
        stream.emitted_mel_frames += ready_frames
        keep_from = stream.emitted_mel_frames * audio_encoder.hop_samples
        stream.padded_samples = stream.padded_samples[
            keep_from - stream.sample_offset :
        ]
        stream.sample_offset = keep_from
        return frames

    def push(self, stream: NexTickAudioStream, samples: torch.Tensor) -> None:
        """Adds mono float samples; the log-mel frames they complete wait for encode."""
        stream.validate_push(samples)
        samples = samples.to(self.device, torch.float32)
        preemphasis = self.audio_encoder.preemphasis
        if stream.previous_sample is None:
            emphasized = torch.cat(
                (samples[:1], samples[1:] - preemphasis * samples[:-1])
            )
        else:
            emphasized = samples - preemphasis * torch.cat(
                (stream.previous_sample, samples[:-1])
            )
        stream.previous_sample = samples[-1:]
        half_window = self.audio_encoder.fft_size // 2
        received_before = stream.received_samples
        stream.received_samples += len(samples)
        stream.padded_samples = torch.cat((stream.padded_samples, emphasized))
        if received_before > half_window:
            pass
        elif stream.received_samples <= half_window:
            # The left reflection needs samples 1..fft_size / 2; hold everything until they have arrived.
            return
        else:
            left_reflection = stream.padded_samples[1 : half_window + 1].flip(0)
            stream.padded_samples = torch.cat((left_reflection, stream.padded_samples))
        frames = self.mel_frames(stream, stream.received_samples + half_window)
        stream.pending_mel_frames = torch.cat((stream.pending_mel_frames, frames))

    def push_batch(
        self, streams: list[NexTickAudioStream], sample_chunks: list[torch.Tensor]
    ) -> None:
        """Share one transfer and STFT across streams with matching sample windows."""
        if len(streams) != len(sample_chunks):
            raise ValueError("push_batch expects one sample chunk per stream")
        else:
            pass
        audio_encoder = self.audio_encoder
        half_window = audio_encoder.fft_size // 2
        hop_samples = audio_encoder.hop_samples
        groups: dict[
            tuple[int, int, int],
            list[tuple[NexTickAudioStream, torch.Tensor, torch.Tensor]],
        ] = {}
        first_groups: dict[int, list[tuple[NexTickAudioStream, torch.Tensor]]] = {}
        partial_starts: list[tuple[NexTickAudioStream, torch.Tensor]] = []
        for stream, samples in zip(streams, sample_chunks, strict=True):
            stream.validate_push(samples)
            if stream.received_samples == 0 and len(samples) > half_window:
                first_groups.setdefault(len(samples), []).append((stream, samples))
            elif (
                stream.received_samples <= half_window or stream.previous_sample is None
            ):
                partial_starts.append((stream, samples))
            else:
                offset = stream.emitted_mel_frames * hop_samples - stream.sample_offset
                shape = (len(samples), stream.padded_samples.shape[0], offset)
                groups.setdefault(shape, []).append(
                    (stream, samples, stream.previous_sample)
                )

        for stream, samples in partial_starts:
            self.push(stream, samples)
        for chunk_length, first_group in first_groups.items():
            ready_frames = (
                half_window + chunk_length - audio_encoder.fft_size
            ) // hop_samples + 1
            if len(first_group) == 1 or ready_frames <= 0:
                for stream, samples in first_group:
                    self.push(stream, samples)
                continue
            else:
                pass
            first_streams, first_chunks = zip(*first_group, strict=True)
            batch_samples = torch.stack(first_chunks).to(self.device, torch.float32)
            emphasized = torch.cat(
                (
                    batch_samples[:, :1],
                    batch_samples[:, 1:]
                    - audio_encoder.preemphasis * batch_samples[:, :-1],
                ),
                dim=1,
            )
            left_reflection = emphasized[:, 1 : half_window + 1].flip(1)
            padded = torch.cat((left_reflection, emphasized), dim=1)
            self.append_mel_batch(first_streams, batch_samples, padded, 0, ready_frames)

        for (chunk_length, padded_length, offset), group in groups.items():
            ready_frames = (
                padded_length + chunk_length - offset - audio_encoder.fft_size
            ) // hop_samples + 1
            if len(group) == 1 or ready_frames <= 0:
                for stream, samples, _ in group:
                    self.push(stream, samples)
                continue
            else:
                pass

            group_streams, chunks, previous_samples = zip(*group, strict=True)
            batch_samples = torch.stack(chunks).to(self.device, torch.float32)
            emphasized = batch_samples - audio_encoder.preemphasis * torch.cat(
                (torch.stack(previous_samples), batch_samples[:, :-1]), dim=1
            )
            history = torch.stack([stream.padded_samples for stream in group_streams])
            padded = torch.cat((history, emphasized), dim=1)
            self.append_mel_batch(
                group_streams, batch_samples, padded, offset, ready_frames
            )

    def append_mel_batch(
        self,
        streams: tuple[NexTickAudioStream, ...],
        batch_samples: torch.Tensor,
        padded: torch.Tensor,
        offset: int,
        ready_frames: int,
    ) -> None:
        """Keep only the compact batch of tails and pending frames between pushes."""
        frames_batch = self.log_mel_batch(padded, offset, ready_frames)
        keep_relative = offset + ready_frames * self.audio_encoder.hop_samples
        last_samples = batch_samples[:, -1:].clone().unbind(0)
        kept_tails = padded[:, keep_relative:].clone().unbind(0)
        pending = [stream.pending_mel_frames for stream in streams]
        pending_count = pending[0].shape[0]
        if not all(frames.shape[0] == pending_count for frames in pending):
            updated_pending = tuple(
                torch.cat((previous, frames)) if previous.shape[0] else frames.clone()
                for previous, frames in zip(
                    pending, frames_batch.unbind(0), strict=True
                )
            )
        elif pending_count:
            updated_pending = torch.cat(
                (torch.stack(pending), frames_batch), dim=1
            ).unbind(0)
        else:
            updated_pending = frames_batch.clone().unbind(0)

        for row, stream in enumerate(streams):
            stream.previous_sample = last_samples[row]
            stream.received_samples += batch_samples.shape[1]
            stream.emitted_mel_frames += ready_frames
            stream.padded_samples = kept_tails[row]
            stream.sample_offset += keep_relative
            stream.pending_mel_frames = updated_pending[row]

    def finish(self, stream: NexTickAudioStream) -> None:
        """Ends the audio: the right reflection completes the last log-mel frames, and the next encode flushes the partial chunk."""
        half_window = self.audio_encoder.fft_size // 2
        if stream.is_finished or stream.received_samples <= half_window:
            raise ValueError(
                "finish needs more than fft_size / 2 samples and is called once"
            )
        else:
            pass
        right_reflection = stream.padded_samples[-half_window - 1 : -1].flip(0)
        stream.padded_samples = torch.cat((stream.padded_samples, right_reflection))
        frames = self.mel_frames(stream, stream.received_samples + 2 * half_window)
        stream.pending_mel_frames = torch.cat((stream.pending_mel_frames, frames))
        stream.is_finished = True

    def next_chunk_mel_frames(self, stream: NexTickAudioStream) -> int:
        """Log-mel frames the stream's next encoder chunk takes, or 0 when it has no chunk ready."""
        shape = self.audio_encoder.chunk_shape
        is_first_chunk = stream.encoded_chunks == 0
        chunk_mel_frames = (
            shape.first_mel_frames if is_first_chunk else shape.mel_frames
        )
        pending_mel_frames = stream.pending_mel_frames.shape[0]
        if pending_mel_frames >= chunk_mel_frames:
            return chunk_mel_frames
        elif stream.is_finished and pending_mel_frames >= (
            shape.first_min_mel_frames if is_first_chunk else shape.min_mel_frames
        ):
            return pending_mel_frames
        else:
            return 0

    @torch.inference_mode()
    def encode(self, streams: list[NexTickAudioStream]) -> list[torch.Tensor]:
        """Encodes every ready chunk of the streams, batching equal shapes; returns each stream's new projected frames."""
        new_frames: list[list[torch.Tensor]] = [[] for _ in streams]
        shape = self.audio_encoder.chunk_shape
        while True:
            groups: dict[tuple[bool, bool, int], list[int]] = {}
            for index, stream in enumerate(streams):
                chunk_mel_frames = self.next_chunk_mel_frames(stream)
                if chunk_mel_frames:
                    is_last_chunk = (
                        stream.is_finished
                        and stream.pending_mel_frames.shape[0] < shape.mel_frames
                    )
                    groups.setdefault(
                        (stream.encoded_chunks == 0, is_last_chunk, chunk_mel_frames),
                        [],
                    ).append(index)
                else:
                    pass
            if not groups:
                break
            else:
                pass
            for (
                is_first_chunk,
                is_last_chunk,
                chunk_mel_frames,
            ), indices in groups.items():
                if is_last_chunk:
                    captured_batches = {}
                elif is_first_chunk and chunk_mel_frames == shape.first_mel_frames:
                    captured_batches = self.captured_first_batches
                elif not is_first_chunk and chunk_mel_frames == shape.mel_frames:
                    captured_batches = self.captured_batches
                else:
                    captured_batches = {}
                batch_size = max(captured_batches, default=0)
                pieces = (
                    [
                        indices[start : start + batch_size]
                        for start in range(0, len(indices), batch_size)
                    ]
                    if captured_batches
                    else [indices]
                )
                for piece in pieces:
                    mel_chunks = torch.stack(
                        [
                            streams[index].pending_mel_frames[:chunk_mel_frames]
                            for index in piece
                        ]
                    )
                    slot_ids = torch.tensor(
                        [streams[index].slot.slot_id for index in piece],
                        device=self.device,
                    )
                    captured = (
                        captured_batches[
                            min(size for size in captured_batches if size >= len(piece))
                        ]
                        if captured_batches
                        else None
                    )
                    if captured is None:
                        encoder_frames = encode_chunks(
                            self.audio_encoder,
                            mel_chunks,
                            slot_ids,
                            self.pool,
                            is_first_chunk=is_first_chunk,
                            is_last_chunk=is_last_chunk,
                        )
                        projected_frames = self.audio_encoder.project(encoder_frames)
                    else:
                        captured.mel_chunks[: len(piece)].copy_(mel_chunks)
                        captured.slot_ids.fill_(self.padding_slot.slot_id)
                        captured.slot_ids[: len(piece)].copy_(slot_ids)
                        captured.graph.replay()
                        # The next replay overwrites the graph's outputs.
                        encoder_frames = (
                            captured.encoder_frames[: len(piece)].clone()
                            if self.record_encoder_frames
                            else captured.encoder_frames
                        )
                        projected_frames = captured.projected_frames[
                            : len(piece)
                        ].clone()
                    for row, index in enumerate(piece):
                        stream = streams[index]
                        stream.pending_mel_frames = stream.pending_mel_frames[
                            chunk_mel_frames:
                        ]
                        stream.encoded_chunks += 1
                        stream.slot.seen_frames += encoder_frames.shape[1]
                        if self.record_encoder_frames:
                            stream.encoder_frames.append(encoder_frames[row])
                        else:
                            pass
                        new_frames[index].append(projected_frames[row])
        output_size = self.audio_encoder.projector[-1].weight.shape[0]
        return [
            (
                torch.cat(frames)
                if frames
                else torch.empty(
                    0,
                    output_size,
                    device=self.device,
                    dtype=self.audio_encoder.projector[-1].weight.dtype,
                )
            )
            for frames in new_frames
        ]
