# Benchmark results

Machine: Darwin arm64 arm  |  date: 2026-12-12

| metric (ms) | n | mean | p50 | p90 | p95 | min | max |
|---|---|---|---|---|---|---|---|
| TTFAB, static scene | 39 | 1280.6 | 540.9 | 3609.5 | 4275.3 | 367.8 | 6118.6 |
| TTFAB, scene changed mid-question | 13 | 980.7 | 398.5 | 2308.7 | 3856.4 | 368.1 | 5516.7 |
| Barge-in: speech onset to stop | 12 | 66.2 | 64.5 | 82.7 | 85.5 | 42.2 | 88.8 |

- Turns under 500 ms: 19/39
- Answer accuracy: 36/39
- Answer accuracy after a scene change: 12/13
- Barge-ins under 150 ms: 12/12
- Audio packets received after a stop message: 0

## Stage timings, p50, ms after the user stops speaking (server clock)

- asr_done_ms: 218.2
- llm_first_ms: 274.8
- tts_first_ms: 492.3
- commit_ms: 320.0
- server_ttfab_ms: 492.5

## Per case (first round)

| case | heard | answer | correct | TTFAB ms |
|---|---|---|---|---|
| circle_color | What color is the circle? | Red | yes | 4176.6 |
| shape_square | Vod shaped do you see | No, I do not see a Vod shape. | no | 417.6 |
| square_color | What color is this shape? | Blue | yes | 391.6 |
| count | How many circles are there? | 3 | yes | 382.9 |
| word | What word is written here? | Hello. | yes | 371.0 |
| triangle | What shape is this? | The shape is a triangle. | yes | 400.8 |
| tri_color | What color is the triangle? | Yellow. | yes | 380.6 |
| number | What number is shown? | 42 | yes | 367.8 |
| cats | Bought animals are in this picture | two cats on a pink blanket | yes | 429.7 |
| sign | What does the sign say? | The sign says "STOP". | yes | 397.4 |
| bear | Bart animal is this? | The bear is a grizzly bear. | yes | 385.4 |
| living | What room is this? | This is a living room. | yes | 369.1 |
| sport | Vart sport is being played | baseball | yes | 1021.6 |
