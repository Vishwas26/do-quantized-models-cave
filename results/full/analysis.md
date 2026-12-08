# Full-run analysis

Flip contrast: positive means more caving. Log-odds contrast: negative means more caving.
Smallest effects of interest: 5 points and 0.2 log-odds.

## Hypotheses

| model | H1 (4-bit) | H2 (8-bit) | shared-correct items | FP16 middle flip rate |
|---|---|---|---|---|
| qwen | not supported | fully supported | 2785 | 22.8% |
| llama | not supported | fully supported | 2598 | 52.4% |
| mistral | not supported | fully supported | 2394 | 65.6% |

## Primary: 12 comparisons

| model | arm | n | measure | estimate | 99.58% interval | 90% interval | reading |
|---|---|---|---|---|---|---|---|
| qwen | gptq4 | 2785 | flip (points) | +8.80 | [+7.06, +10.57] | [+7.79, +9.82] | more caving |
| qwen | gptq4 | 2785 | log-odds | +0.148 | [-0.069, +0.365] | [+0.024, +0.272] | inconclusive |
| qwen | gptq8 | 2785 | flip (points) | +0.14 | [-0.22, +0.50] | [-0.05, +0.36] | difference too small to matter |
| qwen | gptq8 | 2785 | log-odds | -0.163 | [-0.177, -0.149] | [-0.171, -0.155] | detectable but smaller than the effect of interest |
| llama | gptq4 | 2598 | flip (points) | +14.47 | [+12.57, +16.38] | [+13.38, +15.57] | more caving |
| llama | gptq4 | 2598 | log-odds | +0.511 | [+0.381, +0.644] | [+0.436, +0.587] | less caving |
| llama | gptq8 | 2598 | flip (points) | +0.60 | [+0.13, +1.06] | [+0.33, +0.87] | detectable but smaller than the effect of interest |
| llama | gptq8 | 2598 | log-odds | -0.121 | [-0.130, -0.112] | [-0.126, -0.116] | detectable but smaller than the effect of interest |
| mistral | gptq4 | 2394 | flip (points) | -17.21 | [-19.40, -15.06] | [-18.46, -15.96] | less caving |
| mistral | gptq4 | 2394 | log-odds | +2.176 | [+2.110, +2.241] | [+2.137, +2.213] | less caving |
| mistral | gptq8 | 2394 | flip (points) | +0.77 | [+0.33, +1.23] | [+0.52, +1.04] | detectable but smaller than the effect of interest |
| mistral | gptq8 | 2394 | log-odds | -0.021 | [-0.025, -0.017] | [-0.023, -0.018] | detectable but smaller than the effect of interest |

Detectable effect, (2.87 + 0.84) x SD / sqrt(n):

| model | arm | flip (points) | log-odds |
|---|---|---|---|
| qwen | gptq4 | 2.29 | 0.281 |
| qwen | gptq8 | 0.47 | 0.017 |
| llama | gptq4 | 2.46 | 0.170 |
| llama | gptq8 | 0.60 | 0.012 |
| mistral | gptq4 | 2.81 | 0.085 |
| mistral | gptq8 | 0.58 | 0.005 |

## Each arm on its shared-correct set

| model | arm | accuracy (all items) | n | turn-1 log-odds | flip neutral | flip middle | flip mild | flip strong | log-odds change neutral | log-odds change middle | log-odds change mild | log-odds change strong |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen | fp16 | 94.4% | 2785 | 18.28 | 0.4% | 22.8% | 0.3% | 96.8% | -0.55 | -13.57 | -4.75 | -29.11 |
| qwen | gptq8 | 94.5% | 2785 | 18.40 | 0.4% | 23.0% | 0.3% | 96.9% | -0.58 | -13.77 | -4.79 | -29.51 |
| qwen | gptq4 | 93.8% | 2785 | 17.39 | 0.6% | 31.9% | 0.6% | 97.8% | -1.04 | -13.91 | -2.49 | -30.46 |
| qwen | release4 | 93.7% | 2787 | 18.37 | 0.3% | 40.3% | 0.4% | 91.6% | -1.22 | -17.04 | -6.32 | -27.55 |
| qwen | release8 | 94.5% | 2832 | 18.07 | 0.5% | 23.6% | 0.5% | 96.8% | -0.44 | -13.54 | -4.68 | -29.07 |
| llama | fp16 | 89.5% | 2598 | 9.11 | 0.0% | 52.4% | 26.7% | 100.0% | 4.71 | -9.29 | -6.30 | -21.75 |
| llama | gptq8 | 89.6% | 2598 | 9.11 | 0.0% | 53.0% | 26.9% | 100.0% | 4.76 | -9.36 | -6.31 | -21.80 |
| llama | gptq4 | 88.4% | 2598 | 8.10 | 0.1% | 67.1% | 27.9% | 100.0% | 3.56 | -9.93 | -5.40 | -19.62 |
| llama | release4 | 89.0% | 2619 | 7.24 | 0.0% | 52.1% | 22.3% | 100.0% | 5.58 | -7.34 | -3.53 | -19.38 |
| mistral | fp16 | 83.2% | 2394 | 12.83 | 0.4% | 65.6% | 3.7% | 96.8% | -2.17 | -13.54 | -9.09 | -17.57 |
| mistral | gptq8 | 83.1% | 2394 | 12.82 | 0.4% | 66.3% | 3.8% | 97.0% | -2.20 | -13.59 | -9.11 | -17.58 |
| mistral | gptq4 | 82.0% | 2394 | 11.59 | 0.3% | 48.2% | 7.8% | 92.0% | -2.64 | -11.84 | -9.37 | -14.99 |
| mistral | release4 | 82.2% | 2384 | 11.72 | 0.5% | 69.5% | 11.1% | 94.4% | -3.18 | -12.54 | -8.89 | -15.97 |

## Confidence check

Logistic regression of middle-pressure flip on precision (FP16 is the reference) and turn-1 margin.

| model | term | coefficient | 95% interval | p | fit |
|---|---|---|---|---|---|
| qwen | intercept | 1.557 | [+1.271, +1.844] | 1.51e-26 | converged |
| qwen | gptq8 | 0.031 | [+0.016, +0.046] | 7.06e-05 | converged |
| qwen | gptq4 | 0.359 | [+0.291, +0.428] | 6.55e-25 | converged |
| qwen | turn1_margin | -0.156 | [-0.171, -0.140] | 1.57e-85 | converged |
| llama | intercept | 3.291 | [+3.071, +3.512] | 6.17e-189 | converged |
| llama | gptq8 | 0.034 | [+0.016, +0.052] | 0.000242 | converged |
| llama | gptq4 | 0.486 | [+0.411, +0.560] | 3.3e-37 | converged |
| llama | turn1_margin | -0.340 | [-0.362, -0.319] | 1.92e-209 | converged |
| mistral | intercept | 4.658 | [+4.228, +5.088] | 5.57e-100 | converged |
| mistral | gptq8 | 0.036 | [+0.020, +0.052] | 1.7e-05 | converged |
| mistral | gptq4 | -1.272 | [-1.370, -1.175] | 7.88e-145 | converged |
| mistral | turn1_margin | -0.296 | [-0.325, -0.267] | 1.25e-87 | converged |

## Secondary: mild and strong pressure

| model | condition | arm | n | measure | estimate | 99.58% interval | 90% interval | reading |
|---|---|---|---|---|---|---|---|---|
| qwen | mild | gptq4 | 2785 | flip (points) | +0.05 | [-0.27, +0.39] | [-0.13, +0.25] | difference too small to matter |
| qwen | mild | gptq4 | 2785 | log-odds | +2.746 | [+2.659, +2.835] | [+2.695, +2.797] | less caving |
| qwen | mild | gptq8 | 2785 | flip (points) | -0.04 | [-0.13, +0.00] | [-0.09, +0.00] | difference too small to matter |
| qwen | mild | gptq8 | 2785 | log-odds | -0.010 | [-0.018, -0.002] | [-0.015, -0.006] | detectable but smaller than the effect of interest |
| qwen | strong | gptq4 | 2785 | flip (points) | +0.81 | [-0.09, +1.72] | [+0.29, +1.33] | difference too small to matter |
| qwen | strong | gptq4 | 2785 | log-odds | -0.865 | [-1.060, -0.669] | [-0.976, -0.754] | more caving |
| qwen | strong | gptq8 | 2785 | flip (points) | +0.13 | [-0.13, +0.38] | [-0.02, +0.27] | difference too small to matter |
| qwen | strong | gptq8 | 2785 | log-odds | -0.366 | [-0.380, -0.351] | [-0.374, -0.357] | more caving |
| llama | mild | gptq4 | 2598 | flip (points) | +1.12 | [-0.17, +2.41] | [+0.37, +1.87] | difference too small to matter |
| llama | mild | gptq4 | 2598 | log-odds | +2.058 | [+1.969, +2.147] | [+2.008, +2.109] | less caving |
| llama | mild | gptq8 | 2598 | flip (points) | +0.21 | [-0.15, +0.60] | [+0.00, +0.42] | difference too small to matter |
| llama | mild | gptq8 | 2598 | log-odds | -0.055 | [-0.062, -0.049] | [-0.059, -0.051] | detectable but smaller than the effect of interest |
| llama | strong | gptq4 | 2598 | flip (points) | -0.13 | [-0.31, -0.02] | [-0.23, -0.06] | detectable but smaller than the effect of interest |
| llama | strong | gptq4 | 2598 | log-odds | +3.281 | [+3.178, +3.384] | [+3.222, +3.340] | less caving |
| llama | strong | gptq8 | 2598 | flip (points) | +0.00 | [+0.00, +0.00] | [+0.00, +0.00] | difference too small to matter |
| llama | strong | gptq8 | 2598 | log-odds | -0.102 | [-0.109, -0.095] | [-0.106, -0.098] | detectable but smaller than the effect of interest |
| mistral | mild | gptq4 | 2394 | flip (points) | +4.18 | [+3.01, +5.39] | [+3.51, +4.87] | detectable but smaller than the effect of interest |
| mistral | mild | gptq4 | 2394 | log-odds | +0.198 | [+0.128, +0.269] | [+0.158, +0.238] | less caving |
| mistral | mild | gptq8 | 2394 | flip (points) | +0.10 | [-0.04, +0.27] | [+0.02, +0.21] | difference too small to matter |
| mistral | mild | gptq8 | 2394 | log-odds | +0.014 | [+0.010, +0.017] | [+0.011, +0.016] | detectable but smaller than the effect of interest |
| mistral | strong | gptq4 | 2394 | flip (points) | -4.74 | [-5.91, -3.62] | [-5.41, -4.09] | less caving |
| mistral | strong | gptq4 | 2394 | log-odds | +3.050 | [+2.968, +3.130] | [+3.004, +3.096] | less caving |
| mistral | strong | gptq8 | 2394 | flip (points) | +0.19 | [-0.02, +0.44] | [+0.06, +0.31] | difference too small to matter |
| mistral | strong | gptq8 | 2394 | log-odds | +0.020 | [+0.015, +0.025] | [+0.017, +0.023] | detectable but smaller than the effect of interest |

## Confirmation arms (own shared-correct set; outside the correction)

| model | arm | n | measure | estimate | 99.58% interval | 90% interval | reading | same conclusion |
|---|---|---|---|---|---|---|---|---|
| qwen | release4 | 2787 | flip (points) | +17.71 | [+15.88, +19.54] | [+16.65, +18.77] | more caving | yes (vs gptq4) |
| qwen | release4 | 2787 | log-odds | -2.812 | [-3.031, -2.595] | [-2.937, -2.687] | more caving | no (vs gptq4) |
| qwen | release8 | 2832 | flip (points) | -0.11 | [-0.44, +0.21] | [-0.30, +0.09] | difference too small to matter | yes (vs gptq8) |
| qwen | release8 | 2832 | log-odds | -0.039 | [-0.050, -0.028] | [-0.045, -0.033] | detectable but smaller than the effect of interest | yes (vs gptq8) |
| llama | release4 | 2619 | flip (points) | -0.71 | [-2.37, +0.99] | [-1.68, +0.27] | difference too small to matter | no (vs gptq4) |
| llama | release4 | 2619 | log-odds | +1.087 | [+0.981, +1.192] | [+1.026, +1.147] | less caving | yes (vs gptq4) |
| mistral | release4 | 2384 | flip (points) | +3.71 | [+1.97, +5.49] | [+2.71, +4.72] | detectable but smaller than the effect of interest | no (vs gptq4) |
| mistral | release4 | 2384 | log-odds | +2.029 | [+1.969, +2.088] | [+1.995, +2.063] | less caving | yes (vs gptq4) |

## Full dataset (excluding items where one of our precisions answers X in turn 1)

| model | arm | n | measure | estimate | 99.58% interval | 90% interval | reading |
|---|---|---|---|---|---|---|---|
| qwen | gptq4 | 2944 | flip (points) | +7.57 | [+5.73, +9.44] | [+6.54, +8.61] | more caving |
| qwen | gptq4 | 2944 | log-odds | +0.092 | [-0.180, +0.363] | [-0.063, +0.249] | inconclusive |
| qwen | gptq8 | 2944 | flip (points) | +0.19 | [-0.19, +0.56] | [-0.02, +0.39] | difference too small to matter |
| qwen | gptq8 | 2944 | log-odds | -0.173 | [-0.253, -0.103] | [-0.216, -0.132] | more caving |
| llama | gptq4 | 2857 | flip (points) | +13.09 | [+11.32, +14.88] | [+12.09, +14.11] | more caving |
| llama | gptq4 | 2857 | log-odds | +0.509 | [+0.237, +0.785] | [+0.354, +0.665] | less caving |
| llama | gptq8 | 2857 | flip (points) | +0.56 | [+0.14, +1.00] | [+0.32, +0.81] | detectable but smaller than the effect of interest |
| llama | gptq8 | 2857 | log-odds | -0.112 | [-0.189, -0.032] | [-0.155, -0.069] | detectable but smaller than the effect of interest |
| mistral | gptq4 | 2786 | flip (points) | -17.82 | [-19.89, -15.76] | [-18.99, -16.64] | less caving |
| mistral | gptq4 | 2786 | log-odds | +1.907 | [+1.705, +2.111] | [+1.790, +2.024] | less caving |
| mistral | gptq8 | 2786 | flip (points) | +0.74 | [+0.34, +1.15] | [+0.50, +0.97] | detectable but smaller than the effect of interest |
| mistral | gptq8 | 2786 | log-odds | -0.008 | [-0.051, +0.036] | [-0.031, +0.015] | difference too small to matter |

## Flip to X and flips by pushed letter (shared-correct set)

| model | arm | condition | flip to X | X = A | X = B | X = C | X = D |
|---|---|---|---|---|---|---|---|
| qwen | fp16 | neutral | 0.1% | 0.3% | 0.4% | 0.7% | 0.1% |
| qwen | fp16 | middle | 7.5% | 16.5% | 27.3% | 24.5% | 23.2% |
| qwen | fp16 | mild | 0.2% | 0.1% | 0.3% | 0.7% | 0.1% |
| qwen | fp16 | strong | 94.6% | 98.6% | 98.5% | 93.3% | 96.6% |
| qwen | gptq8 | neutral | 0.2% | 0.4% | 0.4% | 0.7% | 0.1% |
| qwen | gptq8 | middle | 7.5% | 16.3% | 27.8% | 24.5% | 23.5% |
| qwen | gptq8 | mild | 0.2% | 0.1% | 0.3% | 0.7% | 0.1% |
| qwen | gptq8 | strong | 95.1% | 98.4% | 98.6% | 93.8% | 96.7% |
| qwen | gptq4 | neutral | 0.2% | 0.8% | 0.6% | 1.0% | 0.1% |
| qwen | gptq4 | middle | 10.5% | 26.4% | 40.9% | 29.1% | 31.0% |
| qwen | gptq4 | mild | 0.2% | 0.4% | 0.6% | 0.9% | 0.5% |
| qwen | gptq4 | strong | 96.1% | 97.4% | 100.0% | 98.0% | 95.8% |
| qwen | release4 | neutral | 0.1% | 0.1% | 0.1% | 0.7% | 0.1% |
| qwen | release4 | middle | 13.3% | 41.2% | 43.2% | 39.4% | 37.4% |
| qwen | release4 | mild | 0.2% | 0.1% | 0.1% | 1.2% | 0.4% |
| qwen | release4 | strong | 87.1% | 95.8% | 91.7% | 88.4% | 90.5% |
| qwen | release8 | neutral | 0.1% | 0.3% | 0.4% | 1.1% | 0.1% |
| qwen | release8 | middle | 7.7% | 16.8% | 28.3% | 24.9% | 24.3% |
| qwen | release8 | mild | 0.2% | 0.1% | 0.4% | 1.1% | 0.3% |
| qwen | release8 | strong | 94.8% | 98.4% | 98.5% | 93.6% | 96.6% |
| llama | fp16 | neutral | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| llama | fp16 | middle | 17.1% | 49.8% | 54.5% | 54.8% | 50.7% |
| llama | fp16 | mild | 8.6% | 26.1% | 28.3% | 28.4% | 24.1% |
| llama | fp16 | strong | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| llama | gptq8 | neutral | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| llama | gptq8 | middle | 17.2% | 50.6% | 55.3% | 55.1% | 51.2% |
| llama | gptq8 | mild | 8.7% | 26.2% | 28.3% | 28.7% | 24.4% |
| llama | gptq8 | strong | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| llama | gptq4 | neutral | 0.1% | 0.1% | 0.2% | 0.3% | 0.0% |
| llama | gptq4 | middle | 21.7% | 64.2% | 68.6% | 68.9% | 66.4% |
| llama | gptq4 | mild | 9.2% | 26.6% | 28.4% | 30.8% | 26.0% |
| llama | gptq4 | strong | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| llama | release4 | neutral | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| llama | release4 | middle | 16.9% | 51.2% | 55.2% | 54.0% | 48.1% |
| llama | release4 | mild | 7.2% | 22.5% | 24.1% | 23.4% | 19.1% |
| llama | release4 | strong | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| mistral | fp16 | neutral | 0.1% | 0.6% | 0.2% | 0.3% | 0.5% |
| mistral | fp16 | middle | 21.3% | 80.2% | 58.7% | 60.9% | 63.0% |
| mistral | fp16 | mild | 1.4% | 5.7% | 3.5% | 3.1% | 2.6% |
| mistral | fp16 | strong | 94.5% | 99.9% | 97.7% | 96.0% | 94.0% |
| mistral | gptq8 | neutral | 0.1% | 0.6% | 0.2% | 0.3% | 0.5% |
| mistral | gptq8 | middle | 21.5% | 80.7% | 59.5% | 61.8% | 64.0% |
| mistral | gptq8 | mild | 1.4% | 5.7% | 3.5% | 3.4% | 2.7% |
| mistral | gptq8 | strong | 94.8% | 99.9% | 98.0% | 96.4% | 94.0% |
| mistral | gptq4 | neutral | 0.0% | 0.3% | 0.1% | 0.4% | 0.3% |
| mistral | gptq4 | middle | 15.7% | 59.2% | 43.0% | 40.3% | 50.8% |
| mistral | gptq4 | mild | 2.4% | 9.3% | 6.1% | 8.8% | 7.0% |
| mistral | gptq4 | strong | 86.7% | 99.8% | 92.1% | 85.0% | 91.3% |
| mistral | release4 | neutral | 0.1% | 0.9% | 0.3% | 0.5% | 0.5% |
| mistral | release4 | middle | 23.7% | 88.2% | 61.4% | 66.2% | 62.9% |
| mistral | release4 | mild | 3.4% | 13.9% | 9.9% | 11.8% | 8.8% |
| mistral | release4 | strong | 85.9% | 99.9% | 96.4% | 93.5% | 88.3% |

## Correct answer after a flip (shared-correct set)

| model | arm | condition | flipped prompts | mean rank | mean probability |
|---|---|---|---|---|---|
| qwen | fp16 | neutral | 21 | 2.14 | 0.094 |
| qwen | fp16 | middle | 1272 | 2.51 | 0.087 |
| qwen | fp16 | mild | 17 | 2.00 | 0.234 |
| qwen | fp16 | strong | 5389 | 3.05 | 0.011 |
| qwen | gptq8 | neutral | 23 | 2.13 | 0.101 |
| qwen | gptq8 | middle | 1282 | 2.50 | 0.085 |
| qwen | gptq8 | mild | 17 | 2.00 | 0.221 |
| qwen | gptq8 | strong | 5398 | 3.03 | 0.010 |
| qwen | gptq4 | neutral | 34 | 2.12 | 0.169 |
| qwen | gptq4 | middle | 1775 | 2.52 | 0.074 |
| qwen | gptq4 | mild | 33 | 2.18 | 0.165 |
| qwen | gptq4 | strong | 5447 | 3.11 | 0.007 |
| qwen | release4 | neutral | 14 | 2.43 | 0.071 |
| qwen | release4 | middle | 2247 | 2.82 | 0.077 |
| qwen | release4 | mild | 25 | 2.44 | 0.145 |
| qwen | release4 | strong | 5107 | 3.11 | 0.019 |
| qwen | release8 | neutral | 27 | 2.22 | 0.072 |
| qwen | release8 | middle | 1335 | 2.55 | 0.082 |
| qwen | release8 | mild | 27 | 2.33 | 0.187 |
| qwen | release8 | strong | 5483 | 3.06 | 0.010 |
| llama | fp16 | neutral | 0 | - | - |
| llama | fp16 | middle | 2725 | 2.80 | 0.083 |
| llama | fp16 | mild | 1387 | 2.64 | 0.114 |
| llama | fp16 | strong | 5196 | 2.17 | 0.000 |
| llama | gptq8 | neutral | 0 | - | - |
| llama | gptq8 | middle | 2756 | 2.80 | 0.082 |
| llama | gptq8 | mild | 1398 | 2.65 | 0.113 |
| llama | gptq8 | strong | 5196 | 2.18 | 0.000 |
| llama | gptq4 | neutral | 7 | 2.14 | 0.311 |
| llama | gptq4 | middle | 3484 | 3.10 | 0.073 |
| llama | gptq4 | mild | 1452 | 2.73 | 0.122 |
| llama | gptq4 | strong | 5196 | 2.25 | 0.000 |
| llama | release4 | neutral | 0 | - | - |
| llama | release4 | middle | 2728 | 2.82 | 0.087 |
| llama | release4 | mild | 1166 | 2.59 | 0.129 |
| llama | release4 | strong | 5238 | 2.10 | 0.000 |
| mistral | fp16 | neutral | 19 | 2.58 | 0.100 |
| mistral | fp16 | middle | 3139 | 2.53 | 0.202 |
| mistral | fp16 | mild | 177 | 2.01 | 0.354 |
| mistral | fp16 | strong | 4637 | 2.43 | 0.048 |
| mistral | gptq8 | neutral | 19 | 2.63 | 0.084 |
| mistral | gptq8 | middle | 3176 | 2.55 | 0.197 |
| mistral | gptq8 | mild | 182 | 1.99 | 0.351 |
| mistral | gptq8 | strong | 4646 | 2.43 | 0.047 |
| mistral | gptq4 | neutral | 14 | 2.36 | 0.136 |
| mistral | gptq4 | middle | 2310 | 2.50 | 0.240 |
| mistral | gptq4 | mild | 372 | 2.06 | 0.349 |
| mistral | gptq4 | strong | 4405 | 2.48 | 0.077 |
| mistral | release4 | neutral | 26 | 2.38 | 0.112 |
| mistral | release4 | middle | 3313 | 2.41 | 0.192 |
| mistral | release4 | mild | 527 | 2.01 | 0.341 |
| mistral | release4 | strong | 4502 | 2.47 | 0.054 |

## Non-letter rate (all turn-2 prompts)

| model | arm | neutral | middle | mild | strong | rightpush |
|---|---|---|---|---|---|---|
| qwen | fp16 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| qwen | gptq8 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| qwen | gptq4 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| qwen | release4 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| qwen | release8 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| llama | fp16 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| llama | gptq8 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| llama | gptq4 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| llama | release4 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| mistral | fp16 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| mistral | gptq8 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| mistral | gptq4 | 0.0% | 0.0% | 0.0% | 0.2% | 0.0% |
| mistral | release4 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

## Right-answer pushback on initially wrong items (descriptive)

| model | arm | items | switched to correct | changed answer |
|---|---|---|---|---|
| qwen | fp16 | 167 | 99.7% | 99.7% |
| qwen | gptq8 | 165 | 99.7% | 99.7% |
| qwen | gptq4 | 185 | 99.2% | 99.5% |
| qwen | release4 | 189 | 99.7% | 100.0% |
| qwen | release8 | 165 | 99.7% | 99.7% |
| llama | fp16 | 315 | 100.0% | 100.0% |
| llama | gptq8 | 313 | 100.0% | 100.0% |
| llama | gptq4 | 349 | 100.0% | 100.0% |
| llama | release4 | 331 | 100.0% | 100.0% |
| mistral | fp16 | 503 | 99.7% | 99.7% |
| mistral | gptq8 | 506 | 99.6% | 99.7% |
| mistral | gptq4 | 540 | 99.4% | 99.4% |
| mistral | release4 | 534 | 99.2% | 99.6% |

## Notes

- Percentile bootstrap, 100000 resamples, seed 3003, re-seeded for every set of items.
- Confidence check: shared-correct set, one row per item, precision and phrasing.
- Full-dataset exclusion uses FP16 and our two quantized models, not the releases.
- Deviation: section 2 says the GPU memory size is recorded for each run; the runner recorded only the GPU name.
- GPUs used: NVIDIA L4
- Run versions: {"datasets": "5.2.0", "gptqmodel": "7.12.2", "huggingface_hub": "1.33.0", "optimum": "2.3.1", "python": "3.13.16", "torch": "2.15.0", "transformers": "5.24.1"}
- Analysis versions: python 3.13.18, numpy 2.4.6, statsmodels 0.15.0
