| Metric | Original | V35 | AN36 | AN36 vs V35 (%) |
|---|---:|---:|---:|---:|
| First predict incl. model load (s) | 0.77 | 0.79 | 0.77 | -3.28 |
| Batch 1 mean (ms) | 59.73 | 44.46 | 42.67 | -4.03 |
| Batch 1 median (ms) | 59.43 | 43.68 | 42.26 | -3.25 |
| Batch 1 P95 (ms) | 65.81 | 51.67 | 47.71 | -7.66 |
| Batch 1 faces/s | 16.74 | 22.49 | 23.44 | +4.20 |
| Batch 4 mean (ms) | 245.00 | 162.20 | 156.36 | -3.60 |
| Batch 4 median (ms) | 242.23 | 157.34 | 154.95 | -1.52 |
| Batch 4 P95 (ms) | 269.17 | 196.14 | 176.38 | -10.07 |
| Batch 4 faces/s | 16.33 | 24.66 | 25.58 | +3.73 |
| Video mean (s) | 7.57 | 6.02 | 6.10 | +1.41 |
| Video frames/s | 4.36 | 5.48 | 5.41 | -1.39 |
| Video CPU (%) | 64.79 | 68.78 | 67.30 | -2.15 |
| Video CPU time total (s) | 235.36 | 198.73 | 197.20 | -0.77 |
| Peak process RAM (MiB) | 1466.25 | 799.79 | 811.74 | +1.49 |
| Source duration/wall ratio | 2.13 | 2.67 | 2.64 | -1.39 |

original: 33 frames, 33 faces; prediction counts: {'sad': 25, 'angry': 6, 'neutral': 2}
v35: 33 frames, 33 faces; prediction counts: {'neutral': 26, 'sad': 4, 'angry': 3}
an36: 33 frames, 33 faces; prediction counts: {'neutral': 33}
