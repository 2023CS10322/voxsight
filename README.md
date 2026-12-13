# VoxSight: a streaming multimodal voice agent

Talk to an assistant that is looking through your camera. Audio and video stream
in continuously over one WebSocket; the answer streams back as audio chunk by
chunk. Target: first audio byte in under 500 ms after you stop speaking, and
playback cancelled in under 150 ms when you interrupt.

Repository: https://github.com/2023CS10322/voxsight. Report: [REPORT.md](REPORT.md). Demo video: [demo/out/demo.mp4](demo/out/demo.mp4).

Everything runs locally (VAD, ASR, vision-language model, TTS). No API keys.

```
 browser / client                         server (asyncio)
┌──────────────────┐   PCM16 16 kHz   ┌───────────────────────────────────────────────┐
│ mic  → worklet   │ ───────────────► │ Silero VAD → Endpointer ─┐                    │
│ camera → JPEG 4fps──────────────────► │ KeyframeSelector ──► prefill KV cache (VLM)   │
│                  │                  │        speculate @96 ms ─► ASR → VLM → chunker → TTS
│ playback ◄───────┼── PCM16 chunks ──┤        commit    @320 ms ─► release held audio│
│ stop on interrupt│ ◄── interrupt ───┤ barge-in: 64 ms of speech while audible       │
└──────────────────┘                  └───────────────────────────────────────────────┘
```

## Quick start (Apple silicon)

```bash
scripts/setup.sh        # venv, dependencies, ~1.5 GB of models, benchmark assets
scripts/run.sh          # http://127.0.0.1:8000
```

Open the page, press **Start**, allow mic and camera, and talk. Use headphones
for the most reliable barge-in; browser echo cancellation is enabled, but
speakers can still leak into the microphone.

Keep the laptop **plugged in, lid open, Low Power Mode off**. Sleep and
throttling dominate every latency figure (see REPORT.md).

Linux / Docker: the vision model runs in an OpenAI-compatible server
(llama.cpp); `docker compose up` starts both. The Docker path is **untested**
by the author (no Docker on the dev machine).

## Reproduce the results

```bash
scripts/run.sh &                              # server
.venv/bin/python bench/run_bench.py           # TTFAB, accuracy, barge-in -> bench/results/
.venv/bin/python bench/bench_vision.py        # frame filtering        -> bench/results/vision.md
.venv/bin/python bench/make_demo.py           # simulated demo video   -> demo/out/demo.mp4
.venv/bin/python -m pytest                    # 19 unit tests, no models needed
```

`bench/run_bench.py` is a headless client that behaves like the browser: it
paces microphone audio in real time (one 32 ms chunk per 32 ms), sends camera
frames at 4 fps, and measures on the client from the last speech sample to the
first audio byte received.

## Layout

| path | role |
|---|---|
| `voxsight/vad.py` | Silero VAD (ONNX) and the `Endpointer` state machine |
| `voxsight/vision.py` | `KeyframeSelector`: which camera frames are worth encoding |
| `voxsight/session.py` | per-connection orchestration: ingestion, inference, rendering, barge-in |
| `voxsight/llm/` | VLM backends: `mlx_smolvlm.py` (prefix-cached), `openai_compat.py` |
| `voxsight/asr.py`, `tts.py` | Moonshine ASR, Piper TTS (sherpa-onnx) |
| `voxsight/chunker.py` | token stream to speakable chunks |
| `voxsight/server.py`, `web/` | WebSocket transport and browser client |
| `bench/`, `tests/`, `demo/` | measurement, tests, demo tooling |

## Configuration

Every field in `voxsight/config.py` can be overridden with `VOX_<NAME>`, for
example `VOX_ENDPOINT_MS=256` or `VOX_LLM_BACKEND=openai`.

## Wire protocol

Client to server: binary `0x01 + PCM16 mono 16 kHz`, binary `0x02 + JPEG`, text
`playback_done`, `interrupt_ack`, `reset`. Server to client: binary
`<u8 1, u8 0, u16 chunk, u32 turn> + PCM16`; text `ready`, `vad`, `keyframe`,
`transcript`, `chunk`, `done` (with per-stage metrics), `interrupt`, `error`.
Per-turn metrics are also appended to `runs/metrics.jsonl`.

## Known limits

- English only; single user per process; the MLX model is not shared across threads.
- A 500M-parameter VLM: good at colours, shapes, counts, large text, scene type;
  weak at fine detail and multi-step reasoning.
- The 320 ms endpoint is the TTFAB floor; shorter pauses mid-sentence are
  handled (speculation is discarded) but a deliberate pause longer than 320 ms
  ends the turn. If you resume within 500 ms the two halves are merged.
- No server-side echo cancellation.
