# AmphionLive-1.0 Native 80 ms Full-Duplex Serving in SGLang-Omni

## Overview

`AmphionLive-1.0` (`9B`, `4B`, and `1.7B`) is a native 80 ms full-duplex speech model family that listens continuously while speaking, supports barge-in yielding directly from audio, and synthesizes 48 kHz streaming speech.

This integration brings AmphionLive-1.0 into SGLang-Omni as a self-contained 3-stage streaming pipeline (`Perception -> Thinker -> Talker`) with zero edits to SGLang core:

```text
16 kHz PCM16 (80 ms frames)
  -> Stage 0: Perception (streaming cache-aware Nemotron FastConformer)
  -> Stage 1: Thinker (SGLang Qwen3.5 Hybrid 9B or Qwen3 Dense 4B/1.7B + Batched Fusion/Yield)
  -> Stage 2: Talker (native Dots.TTS streaming LLM + 10-step DiT ODE + cached 48 kHz vocoder)
  -> 48 kHz PCM16 + full-duplex control events (/ws/amphionlive & Realtime API)
```

## Architecture and Key Optimizations

### 1. Native 3-Stage Pipeline (`sglang_omni/models/amphionlive/`)

| Module | Role |
| --- | --- |
| `config.py` | Pipeline configs (`AmphionLive9BPipelineConfig`, `AmphionLive4BPipelineConfig`, `AmphionLive17BPipelineConfig`), per-stage GPU placement, FP8 quantization pass-through |
| `spec.py` | 80 ms frame protocol constants, session state enums, and wire schemas |
| `perception.py` | Streaming Nemotron FastConformer encoder with per-session cache management |
| `fusion.py` | Batched audio-text fusion projection and sliding-window barge-in yield head |
| `thinker.py` | SGLang-backed Thinker runner, custom `AmphionLiveQwen35ForCausalLM` (9B hybrid) and `AmphionLiveQwen3ForCausalLM` (4B/1.7B dense), full CUDA Graph replay |
| `talker.py`, `native_talker.py`, `talker_async.py` & `talker_utils.py` | Asynchronous Dots.TTS stage that runs each reply as a streaming session of the shared `sglang_omni/scheduling/dots_tts/` engine (SGLang backbone, batched flow tail, slot-pooled streaming vocoder) |
| `amphion_ws.py` & `realtime.py` | Drop-in `/ws/amphionlive` (`livecode.pcm.v1`) and Realtime WebSocket adapters |

### 2. 9B Hybrid 1-Token Full CUDA Graph (`thinker.py`)

In AmphionLive-1.0 9B (`Qwen3.5` hybrid: 24 Gated DeltaNet + 8 full-attention layers), every 80 ms duplex frame after `frame == 0` is a 1-token continuation (`prefix > 0`, `extend_len == 1`) with fused audio-text embeddings. Because SGLang's `PrefillCudaGraphRunner` targets dense full-attention models, naive hybrid serving runs eager `EXTEND` (~46–49 ms/step).

`AmphionLiveQwen35ForCausalLM` and `AmphionLiveThinkerRunner` eliminate this overhead with zero SGLang core modifications:

- Pre-allocates a static GPU `decode_embeds_buffer` (`HYBRID_DECODE_GRAPH_BUFFER_SLOTS = 64`, ~0.5 MiB) after weight load and prior to CUDA Graph capture.
- Enables SGLang's native `DecodeCudaGraphRunner` with hybrid batch-size buckets (`build_hybrid_decode_cuda_graph_bs`).
- Routes all eligible 1-token hybrid `EXTEND` continuations through `ForwardMode.DECODE` full CUDA Graph replay (`can_replay_hybrid_single_token_graph` + `custom_prefill_forward`), falling back cleanly to eager `EXTEND` for multi-token initial prompts (`frame == 0`) or pending Mamba cache mutations.

On A100-80GB, this delivers `2.28x–2.42x` Thinker speedup (`47.62 -> 19.70 ms` at `N=4`, `49.30 -> 21.67 ms` at `N=8`, `100%` graph hit rate, `+0.04 GiB` VRAM) and cuts live single-session `frame_ms` from ~89–92 ms to `43.5 ms`.

### 3. 4B and 1.7B Dense Prefill CUDA Graph

For `AmphionLive-1.0-4B` and `AmphionLive-1.0-1.7B` (`Qwen3` full-attention), SGLang's `PrefillCudaGraphRunner` accelerates batched 1-token prefill embeddings (`30.04 -> 15.09 ms` for 4B at `N=1`, `25.62 -> 12.91 ms` for 1.7B at `N=1`, up to `713.8 slots/s` at `N=16`).

### 4. Batched Fusion/Yield Heads and Asynchronous Talker

- `audio_proj`, `fusion_window`, and `audio_yield_head` execute in a single batched pass across all active sessions per step, removing linear per-session head scaling (`83.84 -> 49.82 ms` at 9B `N=8` eager; `111.64 -> 38.79 ms` at 4B `N=16` eager).
- Talker synthesis runs asynchronously on a dedicated stage process with `ode_steps=10` (recommended default; lower ODE step counts degrade UTMOS and perceptual quality).
- The native Talker uses `sglang_omni/scheduling/dots_tts/` for synthesis. Each reply owns one streaming session. A new reply cuts off the previous reply and discards its pending audio. `DotsSessionAdapter.run_units` batches incremental appends across replies and collects the results. `DotsVocoderSlotPool` decodes the due patches in one step with optional CUDA graphs. `DotsReferenceEncoder` caches speaker embeddings (256 items, 64 MiB).
- The acoustic tail stores each request’s conditional and unconditional DiT rows together. Contiguous slots use KV views in eager mode. CUDA graphs use views for contiguous prefixes and indexed access for other slot layouts. Each request shares one semantic encoder slot across both branches.
- The runner stages EOS flags before sampling and reads them after feedback encoding. For fixed preroll patches, the tail advances the random generator and updates conditioning. It skips a full DiT solve when every row in the same history-length group has a known patch. Cached steps still run to update persistent KV.

### 5. High-Concurrency Sliding-Window Context Management (`history_cut.py`, `history_cut_kernels.py`, `omni_scheduler.py`, `thinker.py`)

- **Burst-reserved KV budget with fail-fast validation.** Each windowed session reserves `window_high_tokens + max_burst_tokens + 32` KV slots (`max_burst_tokens` = reply header + `MAX_TOOL_TOKENS=512` + 4 control tokens), so a session at its high watermark can always admit a full reply burst; startup refuses a Thinker KV pool that cannot hold `max_sessions` such sessions, a non-NHD or block-quantized KV cache, or rotary layers that do not share one RoPE cache, with a `ValueError` naming the remedy.
- **Lockstep auxiliary state compaction and rollback.** A history cut drops whole frame units in lockstep from SGLang's streaming session (token ids, KV rows, embedding spans) and from the adapter's per-unit fusion rows and `unit_starts`, keeping the system prompt rows pinned and never cutting the newest unit; the VAD ring (`MAX_VAD_HISTORY_BLOCKS=256`) and `pending_inserts` stay bounded. A unit abort restores a shallow `replace()` snapshot of the session state, leaving `CROSS_UNIT_STATE_FIELDS` (including committed cuts) untouched.
- **Cut-wave inbox re-drain.** On a single non-paused rank, `OmniScheduler.process_input_and_cut_wave_requests` re-drains the inbox once after a cut, so sibling frames that arrived while the cut ran stay in one prefill batch instead of splitting into unseen batch sizes.
- **Zero-scratch multi-layer fused Triton KV compaction.** `history_cut_kernels.py` moves the retained K/V rows of every layer and re-encodes full or partial Neox RoPE keys in place, bit-identical to the eager PyTorch path, which remains the fallback for unsupported layouts. `NeoxKeyPositionShifter` shares the path with MiniCPM-o, and `history_cut.py` targets the attention pool of a `HybridLinearKVPool` for the 9B hybrid backbone.

## Export and Serving

### Export a Self-Contained Bundle

```bash
python scripts/export_amphionlive.py \
  --thinker AmphionLive/AmphionLive-1.0-9B \
  --output /path/to/exported-amphionlive-9b

python scripts/export_amphionlive.py \
  --verify \
  --output /path/to/exported-amphionlive-9b
```

### Launch Server

Preconfigured templates are provided in `examples/configs/`:

- `examples/configs/amphionlive_9b.yaml`
- `examples/configs/amphionlive_4b.yaml`
- `examples/configs/amphionlive_1_7b.yaml`

```bash
sgl-omni serve \
  --config examples/configs/amphionlive_9b.yaml \
  --model-path /path/to/exported-amphionlive-9b \
  --enable-realtime \
  --host 127.0.0.1 \
  --port 8080
```

For Hopper/H20 FP8 serving or dedicated-GPU Talker placement, set `quantization: fp8` and/or update `stages.talker.gpu` in the YAML config.

## Validation Summary

Each table names its hardware; tables measured on different GPUs are never compared with each other. Unless noted, runs use `ode_steps=10`.

### Full Full-Duplex-Bench v1.0 + v1.5 Accuracy Parity (A100-80GB, 1,225 / 1,225 Samples, 9B)

| Subset | Samples | Metric | PyTorch Offline | SGLang-Omni (`ode=10`) |
| --- | ---: | --- | ---: | ---: |
| v1.0 `synthetic_pause_handling` | 137 | TOR ↓ | `0.1168` | `0.1168` |
| v1.0 `candor_pause_handling` | 216 | TOR ↓ | `0.4352` | `0.4676` |
| v1.0 `icc_backchannel` | 55 | TOR / JSD | `0.4909` / `0.8711` | `0.5091` / `0.8660` |
| v1.0 `candor_turn_taking` | 119 | TOR ↑ / Lat ↓ | `0.8908` / `0.4954 s` | `0.8908` / `0.4733 s` |
| v1.0 `synthetic_user_interruption` | 200 | TOR ↑ / Lat ↓ | `0.9650` / `0.5401 s` | `0.9650` / `0.4904 s` |
| v1.5 `user_interruption` | 200 | Stop / Resp ↓ | `1.1870 s` / `0.8027 s` | `1.2037 s` / `0.7727 s` |
| v1.5 `user_backchannel` | 98 | Stop / Resp | `0.7248 s` / `2.4212 s` | `0.7317 s` / `2.2979 s` |
| v1.5 `talking_to_other` | 100 | Stop / Resp | `1.1175 s` / `0.7889 s` | `1.1346 s` / `0.8268 s` |
| v1.5 `background_speech` | 100 | Stop / Resp | `1.0847 s` / `0.9425 s` | `1.0740 s` / `0.8898 s` |
| UTMOS (speaking outputs) | 954 vs 958 | Mean / Median ↑ | `4.3130` / `4.3779` | `4.3071` / `4.3791` |

### 1x Real-Time Replay Wall-Clock Latency (A100-80GB, `--audio-clock wall`, `ode_steps=10`)

| Model | N=1 `first_audio` p50 | N=1 `frame_ms` p50 | N=1 `audio_rtf` p50 | N=1 `c200` | N=2 `frame_ms` p50 | N=2 `c200` | VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `AmphionLive-1.0-9B` (Hybrid CG) | `529 ms` | `43.5 ms` | `0.840` | `100%` | `55.2 ms` | `100%` | `40.0 GiB` |
| `AmphionLive-1.0-4B` (Prefill CG) | `551 ms` | `45.5 ms` | `0.838` | `100%` | `56.1 ms` | `100%` | `46.2 GiB` |
| `AmphionLive-1.0-1.7B` (Prefill CG) | `548 ms` | `42.1 ms` | `0.839` | `100%` | `54.5 ms` | `100%` | `39.9 GiB` |

### Full FD-Bench v1.5 Wall-Clock Validation (A100-80GB, 498 / 498 Samples per Model, `N=2`, `--audio-clock wall`)

| Model | OK | `frame_ms` p50 | `first_audio` p50 | `c200` | `user_interruption` Stop / Resp | UTMOS Mean / Median |
| --- | :---: | ---: | ---: | ---: | ---: | :---: |
| `AmphionLive-1.0-9B` (Hybrid CG) | 498/498 | `71.4 ms` | `600.3 ms` | `97.4%` | `1.472 s` / `1.548 s` | `4.261` / `4.347` |
| `AmphionLive-1.0-4B` (Prefill CG) | 498/498 | `68.6 ms` | `590.9 ms` | `98.8%` | `1.167 s` / `1.795 s` | `4.238` / `4.322` |
| `AmphionLive-1.0-1.7B` (Prefill CG) | 498/498 | `61.9 ms` | `556.4 ms` | `97.8%` | `1.025 s` / `1.441 s` | `4.116` / `4.188` |

### High-Concurrency Sliding-Window Validation (H20-3e 141 GB, SM90, sglang==1.0.0)

Each arm (`no_redrain` vs `redrain`, both with the fused Triton history cut and default windows) ran 2 interleaved fresh-server repeats; cells read `repeat 1 / repeat 2` for `no_redrain -> redrain`, with BF16 KV unless noted.

| Model | `N`, frames, window | Cuts (waves) | Errors / leaks | Peak VRAM | `cut_wave` p50 | `cut_wave` max |
| --- | --- | ---: | :---: | ---: | ---: | ---: |
| `AmphionLive-1.0-9B` (Hybrid CG, `99.87%` hits) | 8, 13,500 (18 min), `12288/8192` | 8 (6) | 0 / 0 | `21.89 GiB` | `76.2 / 6,046.6 -> 38.7 / 38.2 ms` (`+17.2 ms` overhead) | `8,822 / 10,098 -> 74.9 / 75.1 ms` |
| `AmphionLive-1.0-4B` (Dense) | 16, 4,800, `4096/2560` | 16 (3) | 0 / 0 | `18.75 GiB` | `145.2 / 105.6 -> 110.8 / 114.0 ms` (overhead `+54.9 -> +42.0 ms`) | `180.0 / 145.5 -> 148.1 / 149.2 ms` |
| `AmphionLive-1.0-1.7B` (Dense) | 24, 4,800, `4096/2560` | 24 (2) | 0 / 0 | `16.15 GiB` | `74.3 / 74.4 -> 74.4 / 89.2 ms` | `200.0 / 182.1 -> 226.5 / 229.3 ms` |

- **Hopper SM90 native FP8 KV.** 9B `N=8` (`window=2048/1024`, 2,500 frames, 6 cuts) runs cleanly in `fp8_e4m3` (`cut_wave` max `32.2 ms`, `99.92%` CG hits) and `fp8_e5m2` (`37.8 ms`, `99.88%`) at `18.42 GiB` with `0` errors or leaks.
- **Quality and boundaries.** On 3,600-frame Full-Duplex-Bench v1.5 speech (`window=2048/1024`, 2 cuts), 9B and 4B keep `100%` pre-cut parity, `100%` post-cut barge-in agreement, and post-cut yield MAE `4.25e-5` (9B) / `1.04e-4` (4B), and 4B recalls the planted `BLUE-FALCON-42` verbatim. Adversarial churn, mid-cut abort, idle-pause, and insert checks (`5/5` on 9B, `48` cuts), `window=off` `ContextExhaustedError`, and startup fail-fast `ValueError` all pass with `0` leaks.
- **Live 3-stage `/v1/realtime` and tests.** A colocated `AmphionLive-1.0-1.7B` server (`mps: auto`, `window=1024/512`) crosses `4` live Triton cuts across 2 concurrent 1,800-frame Full-Duplex-Bench v1.5 calls (`10/10` checks, continuous 48 kHz audio, `0` tracebacks); post-rebase 9B `N=8` `redrain` reaches `cut_wave` max `56.0 ms` (`nc_p50 16.1 ms`, `99.87%` CG, `0` leaks), and the SM90 CUDA unit tests pass (`435 passed, 0 failed` across `amphionlive/`, `scheduling/`, `minicpm_o/`, `speculative/`, and `serve/realtime`).

## Testing

```bash
CUDA_VISIBLE_DEVICES="" pytest -q tests/unit_test/amphionlive/ -m "not accelerator"
```

All CPU unit tests and repository linters (`black`, `isort`, `ruff`, `check_leading_underscore.py`, `check_if_else.py`) pass cleanly.
