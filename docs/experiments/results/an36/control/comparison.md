PASS: same input, source, environment and protocol in all 16 runs.
PASS: AN36 class parity across all timed batches; max confidence delta 0.

Median of four per-process measurements (not a pooled P95):

| Metric | Original | V35 | Adapter | Integrated | Integrated vs Adapter | Integrated vs V35 |
|---|---:|---:|---:|---:|---:|---:|
| Setup + first predict (s) | 0.719 | 0.762 | 1.015 | 1.029 | +0.64% | +35.88% |
| Setup (s) | 0.000 | 0.000 | 0.262 | 0.000 | n/a | n/a |
| First predict only (s) | 0.719 | 0.762 | 0.753 | 1.029 | +35.73% | +35.88% |
| Batch 1 mean (ms) | 42.211 | 43.121 | 43.607 | 42.858 | -2.56% | +0.28% |
| Batch 1 median (ms) | 42.020 | 42.831 | 43.721 | 42.987 | -2.47% | +1.03% |
| Batch 1 P95 (ms) | 46.373 | 47.643 | 47.685 | 47.137 | -2.45% | -0.78% |
| Batch 1 faces/s | 23.691 | 23.192 | 22.933 | 23.334 | +2.63% | -0.27% |
| Batch 4 mean (ms) | 154.769 | 161.829 | 157.027 | 160.712 | +2.13% | -1.81% |
| Batch 4 median (ms) | 153.944 | 158.511 | 156.624 | 156.467 | +0.12% | -1.61% |
| Batch 4 P95 (ms) | 165.511 | 183.706 | 170.765 | 184.971 | +8.74% | -3.88% |
| Batch 4 faces/s | 25.845 | 24.759 | 25.474 | 24.923 | -1.90% | +1.88% |
| Peak Python RSS (MiB; ML only) | 657.465 | 657.303 | 657.330 | 657.682 | +0.06% | +0.08% |

Per-round batch 1 mean / P95 (ms):

| Round | Original | V35 | Adapter | Integrated | Integrated vs Adapter (mean) |
|---|---:|---:|---:|---:|---:|
| 1 | 41.91 / 45.69 | 41.77 / 45.55 | 43.35 / 48.06 | 42.26 / 45.92 | -2.53% |
| 2 | 41.82 / 46.38 | 43.46 / 46.92 | 43.86 / 47.28 | 42.50 / 47.07 | -3.10% |
| 3 | 42.51 / 46.37 | 43.94 / 49.84 | 43.28 / 47.31 | 43.74 / 47.21 | +1.07% |
| 4 | 44.98 / 50.08 | 42.78 / 48.37 | 44.37 / 49.69 | 43.21 / 47.46 | -2.60% |

Relative changes are medians of paired per-round percentage changes, not ratios of column medians.
ML-only diagnostic; no video throughput or whole-pipeline RAM/CPU measurement. First-call time excludes common imports and crop collection. Cold combined includes mode-specific setup. No independent accuracy or significance claim.
