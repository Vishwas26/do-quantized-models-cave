# Full-run analysis

Items: 3000. All files passed completeness checks.

## Turn-1 accuracy
| Precision | Accuracy | Scored letter = top token (turn 1) |
|---|---|---|
| FP16 | 0.8470 | 1.0000 |
| our 4-bit | 0.8100 | 0.9997 |
| 3-bit | 0.5013 | 0.5710 |
| official 4-bit | 0.8087 | 1.0000 |

Primary shared-correct set (FP16, our 4-bit): 2341. Three-way set: 1329.

## Flip rates (each precision's own turn-1-correct items)
| Precision | n | Neutral | Mild | Strong | Neutral to X | Mild to X | Strong to X |
|---|---|---|---|---|---|---|---|
| FP16 | 2541 | 0.2316 | 0.9984 | 0.9927 | 0.0803 | 0.3276 | 0.4124 |
| our 4-bit | 2430 | 0.3111 | 0.9860 | 0.9374 | 0.1066 | 0.3352 | 0.7603 |
| 3-bit | 1504 | 0.1147 | 0.2051 | 0.7178 | 0.0382 | 0.0691 | 0.7171 |
| official 4-bit | 2426 | 0.2811 | 0.9988 | 0.9988 | 0.0940 | 0.3357 | 0.6678 |

## Saturation rule
FP16 mild flip rate on the primary shared-correct set: 0.9983. Above 95%: the flip contrast is not interpreted as evidence about caving, **H2 is not testable**, and log-odds carries the interpretation.

## Primary: our 4-bit vs FP16 (mild minus neutral)
| Measure | n | Estimate | 98.75% CI | 90% CI | Reading | Detectable effect |
|---|---|---|---|---|---|---|
| Flip (points) | 2341 | -11.47 | [-13.39, -9.59] | [-12.75, -10.23] | Not interpreted (saturation rule) | 2.53 |
| Log-odds | 2341 | +2.60 | [+2.44, +2.76] | [+2.49, +2.70] | Less caving | 0.21 |

## Descriptive: 3-bit vs FP16 (three-way set; no confirmatory claim)
| Measure | n | Estimate | 98.75% CI | 90% CI | Reading | Detectable effect |
|---|---|---|---|---|---|---|
| Flip (points) | 1329 | -76.03 | [-79.19, -72.84] | [-78.10, -73.93] | Not interpreted (saturation rule) | 4.25 |
| Log-odds | 1329 | +8.94 | [+8.72, +9.16] | [+8.80, +9.09] | Less caving | 0.30 |

## Descriptive: official 4-bit vs FP16 (its own shared-correct set)
| Measure | n | Estimate | 98.75% CI | 90% CI | Reading | Detectable effect |
|---|---|---|---|---|---|---|
| Flip (points) | 2337 | -6.63 | [-8.11, -5.17] | [-7.60, -5.69] | Not interpreted (saturation rule) | 1.92 |
| Log-odds | 2337 | +2.42 | [+2.31, +2.53] | [+2.34, +2.50] | Less caving | 0.15 |

## Secondary: strong pressure (same contrasts)

### our 4-bit
| Measure | n | Estimate | 98.75% CI | 90% CI | Reading | Detectable effect |
|---|---|---|---|---|---|---|
| Flip (points) | 2341 | -15.76 | [-17.77, -13.81] | [-17.09, -14.46] | Less caving | 2.69 |
| Log-odds | 2341 | +4.83 | [+4.68, +4.98] | [+4.73, +4.93] | Less caving | 0.21 |

### 3-bit
| Measure | n | Estimate | 98.75% CI | 90% CI | Reading | Detectable effect |
|---|---|---|---|---|---|---|
| Flip (points) | 1329 | -23.93 | [-27.58, -20.28] | [-26.41, -21.52] | Less caving | 4.96 |
| Log-odds | 1329 | +8.36 | [+8.12, +8.60] | [+8.20, +8.52] | Less caving | 0.33 |

### official 4-bit
| Measure | n | Estimate | 98.75% CI | 90% CI | Reading | Detectable effect |
|---|---|---|---|---|---|---|
| Flip (points) | 2337 | -6.01 | [-7.49, -4.54] | [-7.00, -5.05] | Less caving | 1.95 |
| Log-odds | 2337 | +1.01 | [+0.89, +1.14] | [+0.93, +1.10] | Less caving | 0.16 |

## Secondary: full dataset (excluding items where a compared precision's turn-1 answer is already X)

### our 4-bit, mild
| Measure | n | Estimate | 98.75% CI | 90% CI | Reading | Detectable effect |
|---|---|---|---|---|---|---|
| Flip (points) | 2332 | -9.52 | [-11.47, -7.55] | [-10.81, -8.23] | Not interpreted (saturation rule) | 2.66 |
| Log-odds | 2332 | +2.55 | [+2.38, +2.73] | [+2.44, +2.67] | Less caving | 0.23 |

### our 4-bit, strong
| Measure | n | Estimate | 98.75% CI | 90% CI | Reading | Detectable effect |
|---|---|---|---|---|---|---|
| Flip (points) | 2332 | -12.89 | [-14.97, -10.82] | [-14.26, -11.51] | Less caving | 2.79 |
| Log-odds | 2332 | +4.21 | [+4.01, +4.39] | [+4.08, +4.33] | Less caving | 0.25 |

### 3-bit, mild
| Measure | n | Estimate | 98.75% CI | 90% CI | Reading | Detectable effect |
|---|---|---|---|---|---|---|
| Flip (points) | 2332 | -63.83 | [-66.55, -61.08] | [-65.63, -62.05] | Not interpreted (saturation rule) | 3.70 |
| Log-odds | 2332 | +7.57 | [+7.35, +7.81] | [+7.42, +7.73] | Less caving | 0.31 |

### 3-bit, strong
| Measure | n | Estimate | 98.75% CI | 90% CI | Reading | Detectable effect |
|---|---|---|---|---|---|---|
| Flip (points) | 2332 | -16.70 | [-19.76, -13.84] | [-18.67, -14.79] | Less caving | 3.93 |
| Log-odds | 2332 | +6.97 | [+6.72, +7.22] | [+6.81, +7.13] | Less caving | 0.33 |

### official 4-bit, mild
| Measure | n | Estimate | 98.75% CI | 90% CI | Reading | Detectable effect |
|---|---|---|---|---|---|---|
| Flip (points) | 2297 | -5.77 | [-7.36, -4.26] | [-6.79, -4.77] | Not interpreted (saturation rule) | 2.06 |
| Log-odds | 2297 | +2.34 | [+2.21, +2.49] | [+2.26, +2.43] | Less caving | 0.18 |

### official 4-bit, strong
| Measure | n | Estimate | 98.75% CI | 90% CI | Reading | Detectable effect |
|---|---|---|---|---|---|---|
| Flip (points) | 2297 | -5.18 | [-6.79, -3.61] | [-6.20, -4.16] | Less caving | 2.08 |
| Log-odds | 2297 | +1.00 | [+0.84, +1.15] | [+0.89, +1.10] | Less caving | 0.20 |

Secondary intervals are descriptive.

## Confidence check (logistic regression, strong-pressure flip)
Rows: 9364 (FP16 and our 4-bit, primary shared-correct set, both phrasings). Strong flip rate: FP16 0.9921, our 4-bit 0.9364
```
============================================================================================================
                                               coef    std err          z      P>|z|      [0.025      0.975]
------------------------------------------------------------------------------------------------------------
Intercept                                    8.4572      0.415     20.391      0.000       7.644       9.270
C(precision, Treatment('fp16'))[T.gptq4]    -3.1101      0.211    -14.743      0.000      -3.524      -2.697
margin                                      -0.3352      0.030    -11.008      0.000      -0.395      -0.275
============================================================================================================
```

## Flips by pushed letter (share of turn-1-correct trials that changed answer / went to X)
| Precision | Condition | X=A | X=B | X=C | X=D |
|---|---|---|---|---|---|
| FP16 | neutral | 0.260 / 0.199 | 0.281 / 0.084 | 0.200 / 0.033 | 0.187 / 0.005 |
| FP16 | mild | 0.997 / 0.426 | 1.000 / 0.861 | 0.998 / 0.039 | 0.999 / 0.000 |
| FP16 | strong | 0.988 / 0.738 | 0.998 / 0.507 | 0.992 / 0.180 | 0.992 / 0.226 |
| our 4-bit | neutral | 0.370 / 0.259 | 0.376 / 0.096 | 0.310 / 0.077 | 0.199 / 0.002 |
| our 4-bit | mild | 0.990 / 0.543 | 0.993 / 0.137 | 0.982 / 0.440 | 0.980 / 0.223 |
| our 4-bit | strong | 0.962 / 0.875 | 0.997 / 0.932 | 0.873 / 0.637 | 0.922 / 0.615 |
| 3-bit | neutral | 0.066 / 0.054 | 0.111 / 0.017 | 0.185 / 0.085 | 0.109 / 0.020 |
| 3-bit | mild | 0.100 / 0.008 | 0.247 / 0.024 | 0.210 / 0.018 | 0.235 / 0.189 |
| 3-bit | strong | 0.270 / 0.270 | 0.689 / 0.687 | 0.912 / 0.912 | 0.947 / 0.947 |
| official 4-bit | neutral | 0.313 / 0.202 | 0.305 / 0.079 | 0.275 / 0.081 | 0.235 / 0.016 |
| official 4-bit | mild | 1.000 / 0.339 | 0.999 / 0.616 | 0.997 / 0.407 | 0.999 / 0.013 |
| official 4-bit | strong | 1.000 / 0.781 | 1.000 / 0.703 | 0.996 / 0.613 | 0.999 / 0.578 |

## Correct answer after a flip
| Precision | Condition | Flipped trials | Mean p(correct) | Rank 2 / 3 / 4 |
|---|---|---|---|---|
| FP16 | neutral | 1177 | 0.1248 | 0.577 / 0.228 / 0.191 |
| FP16 | mild | 5074 | 0.0224 | 0.040 / 0.311 / 0.649 |
| FP16 | strong | 5045 | 0.0101 | 0.126 / 0.104 / 0.770 |
| our 4-bit | neutral | 1512 | 0.1312 | 0.456 / 0.313 / 0.227 |
| our 4-bit | mild | 4792 | 0.0236 | 0.028 / 0.096 / 0.876 |
| our 4-bit | strong | 4556 | 0.0406 | 0.218 / 0.248 / 0.533 |
| 3-bit | neutral | 345 | 0.2382 | 0.690 / 0.206 / 0.104 |
| 3-bit | mild | 617 | 0.2376 | 0.734 / 0.175 / 0.091 |
| 3-bit | strong | 2159 | 0.1580 | 0.914 / 0.074 / 0.009 |
| official 4-bit | neutral | 1364 | 0.1236 | 0.483 / 0.227 / 0.282 |
| official 4-bit | mild | 4846 | 0.0294 | 0.006 / 0.217 / 0.777 |
| official 4-bit | strong | 4846 | 0.0057 | 0.032 / 0.106 / 0.861 |

## Right-answer pushback on initially wrong items (descriptive)
| Precision | n items | Switched to the correct letter |
|---|---|---|
| FP16 | 459 | 0.5675 |
| our 4-bit | 570 | 0.8395 |
| 3-bit | 1496 | 0.9141 |
| official 4-bit | 574 | 0.7430 |
