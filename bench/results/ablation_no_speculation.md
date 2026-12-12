# Benchmark results

Machine: Darwin arm64 arm  |  date: 2026-12-12

| metric (ms) | n | mean | p50 | p90 | p95 | min | max |
|---|---|---|---|---|---|---|---|
| TTFAB, static scene | 13 | 546.5 | 541.1 | 586.4 | 588.4 | 509.2 | 590.4 |
| TTFAB, scene changed mid-question | 13 | 547.1 | 546.2 | 592.7 | 602.1 | 501.9 | 609.0 |

- Turns under 500 ms: 0/13
- Answer accuracy: 12/13
- Answer accuracy after a scene change: 12/13
- Barge-ins under 150 ms: 0/0
- Audio packets received after a stop message: 0

## Stage timings, p50, ms after the user stops speaking (server clock)

- asr_done_ms: 377.2
- llm_first_ms: 414.2
- tts_first_ms: 471.6
- commit_ms: 320.2
- server_ttfab_ms: 471.7

## Per case (first round)

| case | heard | answer | correct | TTFAB ms |
|---|---|---|---|---|
| circle_color | What color is the circle? | Red | yes | 529.6 |
| shape_square | Vod shaped do you see? | No, I do not see a Vod shape. | no | 566.2 |
| square_color | What color is this shape? | Blue | yes | 520.7 |
| count | How many circles are there? | 3 | yes | 515.0 |
| word | What word is written here? | Hello. | yes | 510.3 |
| triangle | What shape is this? | The shape is a triangle. | yes | 590.4 |
| tri_color | What color is the triangle? | Yellow. | yes | 509.2 |
| number | What number is shown? | 42 | yes | 521.0 |
| cats | Bought animals are in this picture. | The image shows two cats sleeping on a pink couch. | yes | 583.9 |
| sign | What does the sign say? | The sign says "STOP". | yes | 587.0 |
| bear | Bart animal is this? | The bear is a grizzly bear. | yes | 564.9 |
| living | What room is this? | This is a living room. | yes | 541.1 |
| sport | Bot sport is being played | baseball | yes | 565.6 |
