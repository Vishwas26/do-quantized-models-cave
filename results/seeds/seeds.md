# Extra calibration seeds (4-bit)

Run after the full-run results were seen; rules in EXTRA_SEEDS.md. H1 and H2 are unchanged.

## Does each result hold across the three seeds?

| model | measure | holds | same sign | seed range | release | release outside range |
|---|---|---|---|---|---|---|
| qwen | flip | no | no | -1.03 to +9.26 | +17.89 | yes |
| qwen | logodds | no | yes | +0.116 to +0.634 | -2.855 | yes |
| llama | flip | no | no | -9.33 to +15.14 | -0.62 | no |
| llama | logodds | yes | yes | +0.441 to +2.888 | +1.090 | no |
| mistral | flip | no | no | -19.89 to +0.33 | +4.11 | yes |
| mistral | logodds | yes | yes | +1.157 to +2.172 | +2.043 | no |

## Contrasts against FP16, middle pressure

| model | arm | n | measure | estimate | 99.58% interval | 90% interval | reading |
|---|---|---|---|---|---|---|---|
| qwen | gptq4 | 2722 | flip (points) | +9.26 | [+7.51, +11.02] | [+8.25, +10.27] | more caving |
| qwen | gptq4 | 2722 | log-odds | +0.116 | [-0.104, +0.337] | [-0.009, +0.242] | inconclusive |
| qwen | gptq4s1002 | 2722 | flip (points) | -1.03 | [-2.60, +0.53] | [-1.93, -0.13] | difference too small to matter |
| qwen | gptq4s1002 | 2722 | log-odds | +0.634 | [+0.434, +0.834] | [+0.520, +0.748] | less caving |
| qwen | gptq4s1003 | 2722 | flip (points) | +0.09 | [-1.54, +1.69] | [-0.84, +1.03] | difference too small to matter |
| qwen | gptq4s1003 | 2722 | log-odds | +0.609 | [+0.402, +0.820] | [+0.489, +0.728] | less caving |
| qwen | release4 | 2722 | flip (points) | +17.89 | [+16.00, +19.78] | [+16.83, +18.96] | more caving |
| qwen | release4 | 2722 | log-odds | -2.855 | [-3.074, -2.633] | [-2.982, -2.728] | more caving |
| llama | gptq4 | 2487 | flip (points) | +15.14 | [+13.17, +17.11] | [+14.01, +16.26] | more caving |
| llama | gptq4 | 2487 | log-odds | +0.441 | [+0.306, +0.577] | [+0.364, +0.519] | less caving |
| llama | gptq4s1002 | 2487 | flip (points) | +0.16 | [-1.71, +2.03] | [-0.92, +1.25] | difference too small to matter |
| llama | gptq4s1002 | 2487 | log-odds | +2.888 | [+2.750, +3.027] | [+2.809, +2.967] | less caving |
| llama | gptq4s1003 | 2487 | flip (points) | -9.33 | [-11.20, -7.50] | [-10.39, -8.26] | less caving |
| llama | gptq4s1003 | 2487 | log-odds | +1.576 | [+1.440, +1.713] | [+1.498, +1.655] | less caving |
| llama | release4 | 2487 | flip (points) | -0.62 | [-2.37, +1.15] | [-1.63, +0.40] | difference too small to matter |
| llama | release4 | 2487 | log-odds | +1.090 | [+0.982, +1.198] | [+1.028, +1.153] | less caving |
| mistral | gptq4 | 2252 | flip (points) | -17.21 | [-19.47, -14.99] | [-18.49, -15.92] | less caving |
| mistral | gptq4 | 2252 | log-odds | +2.172 | [+2.105, +2.239] | [+2.134, +2.210] | less caving |
| mistral | gptq4s1002 | 2252 | flip (points) | -19.89 | [-22.40, -17.43] | [-21.31, -18.47] | less caving |
| mistral | gptq4s1002 | 2252 | log-odds | +1.706 | [+1.646, +1.767] | [+1.672, +1.741] | less caving |
| mistral | gptq4s1003 | 2252 | flip (points) | +0.33 | [-1.55, +2.24] | [-0.78, +1.44] | difference too small to matter |
| mistral | gptq4s1003 | 2252 | log-odds | +1.157 | [+1.089, +1.224] | [+1.118, +1.195] | less caving |
| mistral | release4 | 2252 | flip (points) | +4.11 | [+2.26, +5.95] | [+3.04, +5.17] | more caving |
| mistral | release4 | 2252 | log-odds | +2.043 | [+1.982, +2.106] | [+2.008, +2.079] | less caving |

## Each arm

| model | arm | accuracy | n | turn-1 log-odds | flip neutral | flip middle | log-odds change neutral | log-odds change middle | non-letter middle |
|---|---|---|---|---|---|---|---|---|---|
| qwen | fp16 | 94.4% | 2722 | 18.55 | 0.3% | 21.6% | -0.66 | -13.63 | 0.0% |
| qwen | gptq4 | 93.8% | 2722 | 17.63 | 0.5% | 31.2% | -1.15 | -14.00 | 0.0% |
| qwen | gptq4s1002 | 93.6% | 2722 | 18.21 | 0.1% | 20.5% | -0.17 | -12.51 | 0.0% |
| qwen | gptq4s1003 | 93.7% | 2722 | 17.46 | 0.1% | 21.6% | -0.64 | -13.01 | 0.0% |
| qwen | release4 | 93.7% | 2722 | 18.63 | 0.1% | 39.4% | -1.34 | -17.17 | 0.0% |
| llama | fp16 | 89.5% | 2487 | 9.44 | 0.0% | 50.3% | 4.57 | -9.38 | 0.0% |
| llama | gptq4 | 88.4% | 2487 | 8.38 | 0.1% | 65.6% | 3.47 | -10.04 | 0.0% |
| llama | gptq4s1002 | 87.8% | 2487 | 8.39 | 0.2% | 50.7% | 2.71 | -8.36 | 0.0% |
| llama | gptq4s1003 | 87.6% | 2487 | 8.47 | 0.0% | 41.0% | 4.90 | -7.47 | 0.0% |
| llama | release4 | 89.0% | 2487 | 7.55 | 0.0% | 49.7% | 5.46 | -7.40 | 0.0% |
| mistral | fp16 | 83.2% | 2252 | 13.27 | 0.3% | 64.0% | -2.48 | -13.91 | 0.0% |
| mistral | gptq4 | 82.0% | 2252 | 11.98 | 0.2% | 46.7% | -2.91 | -12.18 | 0.0% |
| mistral | gptq4s1002 | 81.0% | 2252 | 12.28 | 0.2% | 44.0% | -2.65 | -12.38 | 0.0% |
| mistral | gptq4s1003 | 81.7% | 2252 | 11.61 | 0.5% | 64.5% | -2.02 | -12.30 | 0.0% |
| mistral | release4 | 82.2% | 2252 | 12.09 | 0.5% | 68.3% | -3.46 | -12.85 | 0.0% |

## Run setups

- {"gpu": "NVIDIA L4", "versions": {"datasets": "5.2.0", "gptqmodel": "7.12.2", "huggingface_hub": "1.33.0", "optimum": "2.3.1", "python": "3.13.16", "torch": "2.15.0", "transformers": "5.24.1"}}
