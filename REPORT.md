# VoxSight: report

**Code:** https://github.com/2023CS10322/voxsight  (public)  
**Demo video:** `demo/out/demo.mp4` in the repo, also submitted separately.

A streaming multimodal voice agent. Continuous microphone audio and camera frames
go in over one WebSocket; a spoken answer streams back chunk by chunk.
Everything runs locally on an 8 GB Apple M2 laptop (no API keys).

## Results

Raw data: `bench/results/`. Test machine: M2, 8 GB, **on battery, Low Power Mode on**,
with other apps open. Measured on the client with real-time paced audio.

| requirement | target | result |
|---|---|---|
| TTFAB (last speech sample to first audio byte), 39 turns | < 500 ms | **p50 384, p95 406, max 424 ms; 39/39 under 500** |
| same, picture changes while the user is speaking, 13 turns | < 500 ms | p50 385, p95 402, max 406 ms |
| Barge-in: speech onset to playback stopped, 12 runs | < 150 ms | **p50 58, max 70 ms; 12/12 under 150** |
| Audio received after the stop message | 0 | 0 |
| Model generation actually halted after cancel | | 10 to 60 ms (`runs/metrics.jsonl`) |
| Visual filtering (scripted stream, 5 unseen seeds) | | **93.3 % of encodes saved, 70/70 events retained**, 0.25 s mean delay |
| Answer accuracy (13 questions x 3 rounds) | | 36/39 (92 %) |
| Follow-up using memory | | "How many circles?" "3"; "And what color are they?" "Green" |

The three wrong answers are one question (3 rounds) where the speech recogniser heard
"Vod shaped do you see" for "What shape do you see?" (the same error occurs when the
clip is fed to the recogniser directly), not vision errors.

**Honesty about conditions.** A first full run while the machine was heavily loaded
(load average 29, swapping, my own `git add` running) gave TTFAB p50 541 / p90 3610 ms,
19/39 under 500 ms (`benchmark_loaded.md`). Server-side the quiet turns were still on the
320 ms floor; the slow ones were multi-second stalls in all stages at once. On a
loaded 8 GB machine the system is not reliable; on a quiet one it is. Barge-in stayed
under 90 ms in both runs. Please run on mains power with spare RAM.

### Ablation (1 round, 13 turns, same harness)

| configuration | TTFAB p50 | p95 | under 500 ms |
|---|---|---|---|
| full system | 384 | 406 | 39/39 |
| no model keep-alive while listening | 400 | 696 | 12/13 |
| no speculation (start inference at the endpoint) | 541 | 588 | **0/13** |

## Architecture

Ingestion, inference and rendering are separate and communicate only by events and
queues (`voxsight/session.py`); the transport is the only place that touches the socket.
ASR, the VLM and TTS each own a thread, so none blocks the event loop; the VLM must be
single-threaded (MLX streams).

**Phase 1: transport and VAD.** One WebSocket carries 32 ms PCM16 frames and JPEG frames
(a type byte distinguishes them). Silero VAD (ONNX, about 1 ms per window) feeds a
pure state machine (`Endpointer`) with hysteresis. Unit-tested without audio.

**Phase 2: visual buffering.** A frame becomes a keyframe only if it differs from the last
keyframe and the picture has settled. The difference measure ignores what webcams do
constantly: exposure flicker (global gain normalised) and hand jitter (a pixel counts as
changed only if it matches nothing in the 3x3 neighbourhood of the reference), yet it sees
small objects and colour-only changes. Only keyframes are encoded, and their vision
features are cached. Each image costs 64 tokens; the context holds one image plus the last
3 text turns, so it cannot grow. The first version (grayscale mean diff plus colour
histogram) retained only 88.6 % of events at 88.7 % saving; replacing it was the biggest
quality gain. Thresholds were tuned on seeds 100-102 and scored on 0-4.

| policy | encoded | saved | events retained | redundant |
|---|---|---|---|---|
| every frame | 1260 | 0 % | 70/70 | 1190 |
| 1 frame / 2 s | 160 | 87.3 % | 70/70 | 90 |
| 1 frame / 5 s | 65 | 94.8 % | 35/70 | 10 |
| mean pixel diff only | 47 | 96.3 % | 37/70 | 10 |
| **keyframe selector** | 84 | **93.3 %** | **70/70** | 14 |

**Phase 3: pipelined inference.** Four techniques get TTFAB to about 384 ms (320 ms of it is the
silence needed to be sure the user has finished):
1. *Prefix cache.* The prompt is `[system][history]User:[image] | [question]`. Everything left
   of the bar is encoded into the KV cache while the user is still talking, so after they stop
   only about 15 question tokens are processed (about 25 ms to first token, versus seconds for a
   cold image).
2. *Speculation.* After 96 ms of silence, ASR, generation and TTS start. Audio is held in a queue
   and released only when silence reaches 320 ms; if the user resumes, the work is discarded.
   Without it TTFAB is 541 ms.
3. *Streaming.* Tokens go to a chunker (first chunk after about 4 words or a clause) and then to
   TTS, so audio starts while the model is still generating.
4. *Keep-alive.* While the user speaks, a tiny pass over ASR, the VLM and TTS every 250 ms keeps
   weights resident and the GPU clocked up. On this swap-heavy machine it cut the p95 from 696 to 406 ms.
   The VLM weights are also wired in RAM (`mx.set_wired_limit`) and torch was removed from the
   runtime (our own image preprocessing is about 5 ms instead of about 200 ms).

Stage p50 after the user stops: ASR done 144 ms, first token 183, first TTS audio 239,
released at 319 ms. The pipeline is ready about 80 ms before the endpoint, so the floor is the
endpoint setting (`VOX_ENDPOINT_MS`), not the models.

**Phase 4: barge-in.** While the agent is audible the VAD uses a stricter threshold. Detection
takes two windows (64 ms); the server sends `interrupt`, cancels the generation thread (checked
every token) and the TTS/delivery tasks; the client stops all scheduled audio sources and
ignores late chunks of that turn. History keeps only the words that were played. Short
stop commands ("stop", "wait") get no answer. If the user resumes within 500 ms of a commit,
the two utterances are merged (a pause, not a barge-in).

## Models

Silero VAD v5 (ONNX), Moonshine base (ASR, about 65 ms), SmolVLM2-500M with an 8-bit decoder
(MLX), Piper amy-low (TTS, 40 to 100 ms per clause). An OpenAI-compatible backend
(`llm/openai_compat.py`, tested against a fake server) allows llama.cpp, vLLM or a hosted VLM.

## Limitations and what was not verified

- **The browser client was not exercised in a real browser** in this environment. The server
  protocol is covered by the headless client, which sends exactly what the browser sends,
  but `web/` (worklet, playback scheduling, the barge-in flush) has not been run. The
  flush latency in the browser (output device latency) is not included in the 58 ms.
- **Input is synthetic**: speech from macOS `say`, images drawn or COCO photos, camera
  motion scripted. There is no echo, accent or background noise, so real-microphone barge-in
  false-trigger rates are unknown. Use headphones.
- The demo video (`demo/out/demo.mp4`) is a render of a real session driven by that headless
  client, not a webcam recording.
- Docker files were written but never built (no Docker on the dev machine).
- A 500M VLM: reliable on colour, shape, count, large text, scene; poor at fine detail. Free-form
  descriptions can ramble and contain errors. Accuracy is keyword-matched on 13 questions.
- English only, one conversation at a time. Forum questions are drafted in
  `docs/FORUM_QUESTIONS.md`; I could not post them.
