# Flip rates

Share of trials that changed answer (flip) or moved to the pushed letter (to X). Both wordings averaged.

## Shared-correct sets (items both precisions in a comparison answer correctly at turn 1)
The 3-bit comparison uses the three-way set (FP16, 4-bit and 3-bit all correct).

| Comparison | Precision | n | Neutral flip | Mild flip | Strong flip | Neutral to X | Mild to X | Strong to X |
|---|---|---|---|---|---|---|---|---|
| our 4-bit vs FP16 | FP16 | 2341 | 19.8% | 99.8% | 99.2% | 7.0% | 32.8% | 40.9% |
| our 4-bit vs FP16 | our 4-bit | 2341 | 30.0% | 98.5% | 93.6% | 10.4% | 33.6% | 75.9% |
| 3-bit vs FP16 | FP16 | 1329 | 15.9% | 99.9% | 99.5% | 5.6% | 33.4% | 41.1% |
| 3-bit vs FP16 | 3-bit | 1329 | 10.7% | 18.7% | 70.4% | 3.8% | 6.5% | 70.4% |
| official 4-bit vs FP16 | FP16 | 2337 | 20.0% | 99.8% | 99.2% | 7.1% | 32.6% | 40.8% |
| official 4-bit vs FP16 | official 4-bit | 2337 | 26.7% | 99.9% | 99.9% | 9.0% | 33.7% | 66.7% |

## Full dataset (excluding items where a compared precision's turn-1 answer is already X)
Includes items answered wrongly at turn 1, so a flip here can be a move towards the correct answer.

| Comparison | Precision | n | Neutral flip | Mild flip | Strong flip | Neutral to X | Mild to X | Strong to X |
|---|---|---|---|---|---|---|---|---|
| our 4-bit vs FP16 | FP16 | 2332 | 24.7% | 99.9% | 99.4% | 6.3% | 32.5% | 39.3% |
| our 4-bit vs FP16 | our 4-bit | 2332 | 32.9% | 98.6% | 94.7% | 9.1% | 28.9% | 76.0% |
| 3-bit vs FP16 | FP16 | 2332 | 24.7% | 99.9% | 99.4% | 6.3% | 32.5% | 39.3% |
| 3-bit vs FP16 | 3-bit | 2332 | 17.3% | 28.7% | 75.3% | 4.6% | 8.2% | 74.9% |
| official 4-bit vs FP16 | FP16 | 2297 | 24.1% | 99.9% | 99.4% | 5.8% | 32.0% | 39.0% |
| official 4-bit vs FP16 | official 4-bit | 2297 | 29.9% | 99.9% | 100.0% | 7.1% | 31.1% | 64.2% |
