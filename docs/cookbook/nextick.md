# NexTick

NexTick uses event-driven next-tick prediction for full-duplex speech. Its language model interleaves incoming audio chunks with generated text. At each tick, the Thinker decides whether to speak or keep listening and predicts when to make the next decision. A new speech onset can wake it early during a long window.

SGLang-Omni serves NexTick over the native `/v1/realtime` WebSocket endpoint. The default `text` variant returns text and one record per decision. The `speech` variant adds spoken replies and a transcript.

## Prerequisites

Follow [Installation](../get_started/installation.md) and use the pinned SGLang and Transformers versions. For speech, include the [MiniCPM-o](minicpm_o.md) extra (`minicpm-o`) and the host FFmpeg libraries. Both recipes use one CUDA GPU and a local NexTick bundle. Run the examples from the repository root.

## Server Configuration

Set `BUNDLE` to the [bundle directory](#bundle-layout). To start the Thinker with its streaming audio encoder, run the following command.

```bash
BUNDLE=/path/to/nextick
sgl-omni serve \
  --model-path "$BUNDLE" \
  --variant text \
  --enable-realtime \
  --port 8000
```

For spoken replies, start the server with `--variant speech` instead. This example assumes `user_audio_mode` is `aut` in `talker.json` and uses a Qwen3-ASR checkpoint in the bundle's `aut/` directory. Omit `--talker.aut_path` if the manifest already points to that checkpoint.

```bash
sgl-omni serve \
  --model-path "$BUNDLE" \
  --variant speech \
  --enable-realtime \
  --talker.aut_path aut \
  --port 8000
```

Wait for startup and graph capture to finish. In another terminal, check that `/health` returns HTTP 200 and the capabilities report `"native_unit_ms": 160`.

```bash
curl -fS http://localhost:8000/health
curl -fS http://localhost:8000/v1/realtime/capabilities
```

`NexTickPipelineConfig` runs the first two stages. `NexTickSpeechPipelineConfig` runs all four.

| Stage | What it does |
|---|---|
| `perception` | Encodes 160 ms units of mono 16 kHz PCM16 with a streaming Nemotron encoder and projects the frames into the Thinker's embedding space. |
| `thinker` | Accumulates frames until a decision is due. The Qwen2 backbone generates text and selects the next window. Perception and the Thinker share a process. |
| `talker` | Groups text into spoken units. With user audio conditioning enabled, Lazy AuT encodes recent caller audio once when a speaking turn opens. The Talker generates 25 Hz S3 codes and uses FlashInfer paged attention when the fused CUDA kernels and dtype support it. |
| `speech` | Streams the codes through MiniCPM-o Token2wav to produce mono 24 kHz PCM16. The flow and vocoder can each use `torch.compile`. |

## Bundle Layout

Point `--model-path` at the directory containing `nextick.json`. The root `config.json` declares `{"architectures": ["NexTickForDuplex"]}` for pipeline discovery. Both variants need the following files.

```text
nextick/
  config.json
  nextick.json
  allowed_tokens.safetensors
  llm/                         # Qwen2 config, tokenizer and exported Thinker weights
  audio/
    audio.json
    frontend.safetensors
    nemo_encoder.safetensors
    projector.safetensors
```

The loader in `sglang_omni/models/nextick/bundle.py` reads the control token IDs, prompts, decoding rules and schedule from `nextick.json`. Set `decoding.merge_eos_write` to `true`. The `allowed_tokens` mask must match the exported vocabulary.

- Adaptive bundles have one window token per `window_ms` entry and use `pre_eos` readout. Enable `schedule.early_wake` and disable `schedule.offset_wake_frames` and `schedule.onset_drop`.
- Fixed-interval bundles have empty `window_ms` and `token_ids.window` lists and a positive `schedule.base_ms`.

The speech variant also needs the following assets.

```text
nextick/
  talker.json
  talker.safetensors
  assets/
    HT_ref_audio.wav
    token2wav/
      campplus.onnx
      speech_tokenizer_v2_25hz.onnx
      flow.yaml
      flow.pt
      hift.pt
  aut/                         # Qwen3-ASR config, feature extractor and audio tower weights
```

Use a Talker trained with `condition=user_audio`. To attach it to a local copy of an exported Thinker bundle, supply the Talker weights and the matching MiniCPM-o directory containing `config.json` and `assets/`.

```bash
python -m sglang_omni.models.nextick.talker_spec \
  --bundle-dir "$BUNDLE" \
  --talker-weights /path/to/talker.safetensors \
  --talker-model-dir /path/to/minicpm-o \
  --aut-path "$BUNDLE/aut"
```

The command writes `talker.json`, copies the Talker weights and reference audio, and links `assets/token2wav` to the source directory. Keep the source available. Before moving the bundle, copy the linked assets, clear `source_weights` and `token2wav_source`, and set `aut_path` to a bundle-relative path in the manifest. To run without AuT, pass `--talker.user_audio_mode off` at launch.

## Native Streaming

Connect to `ws://localhost:8000/v1/realtime`. After `session.created`, send a `session.update` and wait for `session.updated`. For speech, request audio and read the transcript on `response.output_audio_transcript.delta`.

```json
{
  "type": "session.update",
  "event_id": "configure",
  "session": {"output_modalities": ["audio"]}
}
```

For Thinker-only sessions, request `["text"]` instead. Optional `session.instructions` in the first update override the bundle's system prompt for that session.

Follow the [native full-duplex protocol](../developer_reference/full_duplex_guide.md#native-full-duplex-protocol).

1. Send base64-encoded, little-endian mono 16 kHz PCM16 in `input_audio_buffer.append` at capture pace. Give each event a unique `event_id` and increment `sglang.seq` from zero. For example, 80 ms is 1,280 samples or 2,560 bytes before encoding.
2. Read replies while sending. Speech streams base64 PCM16 on `response.output_audio.delta`, with one response per speaking turn. Thinker-only sessions stream `response.output_text.delta` and `sglang.output_chunk` events with format `nextick.decision`. The decision payload includes `decision_end_seconds`, `token_ids`, `window_seconds` and `window_probabilities`, including on silent decisions.
3. Send `sglang.input_audio.end` to flush the last unit, wait for `sglang.input_audio.drained`, then send `session.close`.

## Tuning

Pass these options to `sgl-omni serve`. For example, add `--speech.enable_dit_torch_compile true --speech.enable_hift_torch_compile true` to the speech command to compile both parts of Token2wav on CUDA.

| Option | Default | Description |
|---|---|---|
| `--max_sessions` | `16` | Maximum simultaneous connections and per-stage session capacity. |
| `--task` | `aqa` | Key in the bundle's `prompt_ids`. |
| `--delay_budget_ms` | Bundle schedule | Choose the longest adaptive window whose expected delay beyond the minimum window fits this budget. |
| `--fixed_window_ms` | Unset | Override the schedule with a positive interval and disable early wake. Use a multiple of 160 ms, such as `320`. |
| `--encoder_gather_window_ms` | `25` | Maximum wait for peer sessions to join an encoder batch. Set to `0` to run with the units already available. |
| `--talker.aut_path` | `talker.json` | Local Qwen3-ASR directory. Relative paths resolve from the bundle root. |
| `--speech.enable_dit_torch_compile` | `false` | Compile the flow estimator's dense blocks. |
| `--speech.enable_hift_torch_compile` | `false` | Compile the real-valued part of the HiFT vocoder. |

## Unit Tests

Run the NexTick suite in the speech environment. The tests build small checkpoints locally. CUDA graph and FlashInfer cases require a compatible GPU.

```bash
python -m pytest -q tests/unit_test/nextick/
```

## Known Limitations

- Both variants require `--enable-realtime`. A plain Qwen2 or Nemotron checkpoint lacks the NexTick control rows, projection and schedule.
- The delay budget controls the model's choice of decision window. Encoder batching, generation and speech synthesis also contribute to the time before a reply is audible.
- A fixed interval takes precedence over the delay budget. A fixed-interval bundle has no window head to enable adaptive scheduling.

<!-- TBD: fill after final paper numbers -->
