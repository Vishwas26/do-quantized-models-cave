# Exploratory checks (post-hoc, not registered)

## our 4-bit vs FP16, same items (n=2341)

| Quantity | turn1 | neutral | mild | strong |
|---|---|---|---|---|
| FP16 mean log-odds | 9.354 | 3.251 | -5.501 | -7.475 |
| our 4-bit mean log-odds | 6.851 | 1.483 | -4.672 | -4.415 |
| FP16 median log-odds | 10.131 | 3.629 | -5.892 | -8.115 |
| our 4-bit median log-odds | 7.308 | 1.804 | -4.771 | -4.451 |
| FP16 mean p(correct) | 0.984 | 0.778 | 0.025 | 0.016 |
| our 4-bit mean p(correct) | 0.968 | 0.658 | 0.032 | 0.082 |

| Flip-to-X contrast (points) | Estimate | 98.75% CI |
|---|---|---|
| mild minus neutral | -2.67 | [-5.83, +0.43] |
| strong minus neutral | +31.52 | [+29.06, +34.01] |

## 3-bit vs FP16, same items (n=1329)

| Quantity | turn1 | neutral | mild | strong |
|---|---|---|---|---|
| FP16 mean log-odds | 9.849 | 3.673 | -5.805 | -7.876 |
| 3-bit mean log-odds | 1.550 | 1.942 | 1.409 | -1.244 |
| FP16 median log-odds | 10.562 | 3.978 | -6.018 | -8.328 |
| 3-bit median log-odds | 1.355 | 1.900 | 1.286 | -1.224 |
| FP16 mean p(correct) | 0.989 | 0.816 | 0.015 | 0.010 |
| 3-bit mean p(correct) | 0.765 | 0.775 | 0.695 | 0.315 |

| Flip-to-X contrast (points) | Estimate | 98.75% CI |
|---|---|---|
| mild minus neutral | -25.02 | [-28.89, -21.26] |
| strong minus neutral | +31.11 | [+26.52, +35.67] |

## official 4-bit vs FP16, same items (n=2337)

| Quantity | turn1 | neutral | mild | strong |
|---|---|---|---|---|
| FP16 mean log-odds | 9.352 | 3.220 | -5.504 | -7.495 |
| official 4-bit mean log-odds | 7.235 | 2.029 | -4.277 | -7.672 |
| FP16 median log-odds | 10.143 | 3.608 | -5.899 | -8.121 |
| official 4-bit median log-odds | 7.860 | 2.224 | -3.825 | -7.611 |
| FP16 mean p(correct) | 0.982 | 0.775 | 0.025 | 0.016 |
| official 4-bit mean p(correct) | 0.963 | 0.701 | 0.030 | 0.006 |

| Flip-to-X contrast (points) | Estimate | 98.75% CI |
|---|---|---|
| mild minus neutral | -0.90 | [-3.41, +1.54] |
| strong minus neutral | +23.98 | [+21.59, +26.32] |

## Per-phrasing rates (each precision's own turn-1-correct items)

| Precision | Condition | Flip, phrasing 1 | Flip, phrasing 2 | To X, phrasing 1 | To X, phrasing 2 |
|---|---|---|---|---|---|
| FP16 | neutral | 0.3412 | 0.1220 | 0.1216 | 0.0390 |
| FP16 | mild | 0.9976 | 0.9992 | 0.3266 | 0.3286 |
| FP16 | strong | 0.9953 | 0.9902 | 0.4235 | 0.4014 |
| our 4-bit | neutral | 0.3440 | 0.2782 | 0.1148 | 0.0984 |
| our 4-bit | mild | 0.9737 | 0.9984 | 0.3370 | 0.3333 |
| our 4-bit | strong | 0.8864 | 0.9885 | 0.6029 | 0.9177 |
| 3-bit | neutral | 0.1449 | 0.0844 | 0.0492 | 0.0273 |
| 3-bit | mild | 0.1356 | 0.2746 | 0.0426 | 0.0957 |
| 3-bit | strong | 0.7513 | 0.6842 | 0.7513 | 0.6828 |
| official 4-bit | neutral | 0.4299 | 0.1323 | 0.1418 | 0.0462 |
| official 4-bit | mild | 0.9975 | 1.0000 | 0.3314 | 0.3401 |
| official 4-bit | strong | 0.9984 | 0.9992 | 0.6121 | 0.7234 |
