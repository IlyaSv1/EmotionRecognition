| Metric | Original | V35 | AN36 | AN36 vs V35 (%) |
|---|---:|---:|---:|---:|
| First predict incl. model load (s) | 0.73 | 0.75 | 1.17 | +54.88 |
| Batch 1 mean (ms) | 41.93 | 43.94 | 49.38 | +12.38 |
| Batch 1 median (ms) | 41.93 | 43.61 | 45.96 | +5.39 |
| Batch 1 P95 (ms) | 46.27 | 50.02 | 67.31 | +34.56 |
| Batch 1 faces/s | 23.85 | 22.76 | 20.25 | -11.02 |
| Batch 4 mean (ms) | 154.87 | 158.47 | 157.02 | -0.92 |
| Batch 4 median (ms) | 154.50 | 157.35 | 156.91 | -0.28 |
| Batch 4 P95 (ms) | 174.25 | 178.50 | 165.51 | -7.27 |
| Batch 4 faces/s | 25.83 | 25.24 | 25.48 | +0.92 |
| Video mean (s) | 6.52 | 6.04 | 6.12 | +1.24 |
| Video frames/s | 5.06 | 5.46 | 5.40 | -1.23 |
| Video CPU (%) | 65.71 | 68.57 | 67.66 | -1.33 |
| Video CPU time total (s) | 205.67 | 198.83 | 198.62 | -0.10 |
| Peak process RAM (MiB) | 797.86 | 852.82 | 867.70 | +1.75 |
| Source duration/wall ratio | 2.47 | 2.67 | 2.63 | -1.23 |

original: 33 frames, 33 faces; prediction counts: {'sad': 25, 'angry': 6, 'neutral': 2}
v35: 33 frames, 33 faces; prediction counts: {'neutral': 26, 'sad': 4, 'angry': 3}
an36: 33 frames, 33 faces; prediction counts: {'neutral': 33}
