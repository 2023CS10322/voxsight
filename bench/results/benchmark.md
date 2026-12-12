# Benchmark results

Machine: Darwin arm64 arm  |  date: 2026-12-12

| metric (ms) | n | mean | p50 | p90 | p95 | min | max |
|---|---|---|---|---|---|---|---|
| TTFAB, static scene | 39 | 386.4 | 383.6 | 401.3 | 406.3 | 367.2 | 423.5 |
| TTFAB, scene changed mid-question | 13 | 385.4 | 384.6 | 398.7 | 401.7 | 367.7 | 406.2 |
| Barge-in: speech onset to stop | 12 | 59.8 | 58.1 | 63.0 | 66.2 | 57.4 | 70.1 |

- Turns under 500 ms: 39/39
- Answer accuracy: 36/39
- Answer accuracy after a scene change: 12/13
- Barge-ins under 150 ms: 12/12
- Audio packets received after a stop message: 0

## Stage timings, p50, ms after the user stops speaking (server clock)

- asr_done_ms: 143.8
- llm_first_ms: 182.6
- tts_first_ms: 239.3
- commit_ms: 319.4
- server_ttfab_ms: 319.5

## Per case (first round)

| case | heard | answer | correct | TTFAB ms |
|---|---|---|---|---|
| circle_color | What color is the circle? | Red | yes | 398.5 |
| shape_square | Vod shaped do you see | No, I do not see a Vod shape. | no | 405.3 |
| square_color | What color is this shape? | Blue | yes | 389.2 |
| count | How many circles are there? | 3 | yes | 382.3 |
| word | What word is written here? | Hello. | yes | 371.0 |
| triangle | What shape is this? | The shape is a triangle. | yes | 400.2 |
| tri_color | What color is the triangle? | Yellow. | yes | 380.0 |
| number | What number is shown? | 42 | yes | 367.3 |
| cats | Bought animals are in this picture | two cats on a pink blanket | yes | 371.7 |
| sign | What does the sign say? | The sign says "STOP". | yes | 397.4 |
| bear | Bart animal is this? | The bear is a grizzly bear. | yes | 383.6 |
| living | What room is this? | This is a living room. | yes | 400.4 |
| sport | Vart sport is being played | baseball | yes | 388.7 |
