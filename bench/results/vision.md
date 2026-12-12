# Visual buffering benchmark

| policy | frames | encoded | compute saved % | events retained | retention % | redundant | delay s |
|---|---|---|---|---|---|---|---|
| every frame | 1260 | 1260 | 0.0 | 70/70 | 100.0 | 1190 | 0.0 |
| 1 frame / 2 s | 1260 | 160 | 87.3 | 70/70 | 100.0 | 90 | 0.43 |
| 1 frame / 5 s | 1260 | 65 | 94.8 | 35/70 | 50.0 | 10 | 0.43 |
| mean pixel diff only | 1260 | 47 | 96.3 | 37/70 | 52.9 | 10 | 0.03 |
| VoxSight keyframe selector | 1260 | 84 | 93.3 | 70/70 | 100.0 | 14 | 0.25 |
