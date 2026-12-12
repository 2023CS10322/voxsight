# Benchmark results

Machine: Darwin arm64 arm  |  date: 2026-12-12

| metric (ms) | n | mean | p50 | p90 | p95 | min | max |
|---|---|---|---|---|---|---|---|
| TTFAB, static scene | 13 | 450.3 | 399.7 | 473.1 | 695.9 | 367.8 | 1012.2 |
| TTFAB, scene changed mid-question | 13 | 386.0 | 384.2 | 404.4 | 406.3 | 367.8 | 406.9 |

- Turns under 500 ms: 12/13
- Answer accuracy: 12/13
- Answer accuracy after a scene change: 12/13
- Barge-ins under 150 ms: 0/0
- Audio packets received after a stop message: 0

## Stage timings, p50, ms after the user stops speaking (server clock)

- asr_done_ms: 154.7
- llm_first_ms: 225.2
- tts_first_ms: 296.7
- commit_ms: 319.0
- server_ttfab_ms: 319.9

## Per case (first round)

| case | heard | answer | correct | TTFAB ms |
|---|---|---|---|---|
| circle_color | What color is the circle? | Red | yes | 425.3 |
| shape_square | Vod shaped do you see | No, I do not see a Vod shape. | no | 405.0 |
| square_color | What color is this shape? | Blue | yes | 390.1 |
| count | How many circles are there? | 3 | yes | 383.0 |
| word | What word is written here? | Hello. | yes | 371.0 |
| triangle | What shape is this? | The shape is a triangle. | yes | 399.7 |
| tri_color | What color is the triangle? | Yellow. | yes | 1012.2 |
| number | What number is shown? | 42 | yes | 367.8 |
| cats | Bought animals are in this picture | two cats on a pink blanket | yes | 378.9 |
| sign | What does the sign say? | The sign says "STOP". | yes | 398.1 |
| bear | Bart animal is this? | The bear is a grizzly bear. | yes | 485.0 |
| living | What room is this? | This is a living room. | yes | 422.5 |
| sport | Bot sport is being played | baseball | yes | 415.0 |
