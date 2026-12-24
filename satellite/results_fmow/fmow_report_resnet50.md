# Satellite images, resnet50

Design SHA-256: 7e0b3adc2772d5588c9cd40c623f2400eb5016dd2fe1370214085b7b7a2d62fa. 60 categories, 112 target countries.

## Primary tests (98.3% intervals, because there are three; both intervals count)

| Quantity | Mean | Interval over categories | Interval over countries | Categories above zero |
|---|---|---|---|---|
| F1: archive from 3 countries, new country - return visit | +0.0095 | [+0.0041, +0.0150] | [+0.0065, +0.0124] | 46 of 59 |
| F2: that advantage, 3 - 15 countries | +0.0072 | [+0.0016, +0.0128] | [+0.0033, +0.0105] | 41 of 55 |
| F3a: advantage at 3 countries - a third of that at 1 | +0.0062 | [+0.0007, +0.0116] | [+0.0031, +0.0088] | 38 of 58 |
| F3b: a third of the advantage at 1 - that at 15 countries | +0.0007 | [-0.0033, +0.0046] | [-0.0015, +0.0028] | 26 of 54 |

## The curve (95% intervals)

| Countries | Recall before | Gain, new country | Gain, return visit | New - return | Over categories | Over countries | Above zero |
|---|---|---|---|---|---|---|---|
| 1 | 0.028 | +0.028 | +0.018 | +0.0099 | [+0.0040, +0.0158] | [+0.0078, +0.0129] | 45 of 59 |
| 2 | 0.037 | +0.030 | +0.022 | +0.0078 | [+0.0032, +0.0123] | [+0.0057, +0.0096] | 38 of 58 |
| 3 | 0.050 | +0.031 | +0.022 | +0.0095 | [+0.0051, +0.0139] | [+0.0070, +0.0118] | 46 of 59 |
| 5 | 0.052 | +0.030 | +0.024 | +0.0052 | [+0.0023, +0.0080] | [+0.0036, +0.0070] | 45 of 59 |
| 8 | 0.051 | +0.028 | +0.023 | +0.0049 | [+0.0012, +0.0085] | [+0.0030, +0.0065] | 29 of 57 |
| 15 | 0.057 | +0.030 | +0.028 | +0.0023 | [-0.0012, +0.0058] | [+0.0004, +0.0044] | 29 of 55 |

## Line on log2(countries), 53 categories scored at every level (95% intervals over categories)

| | Camera traps | Satellite |
|---|---|---|
| Change per doubling | -0.022 | -0.0021 [-0.00353, -0.000921] |
| Half of the advantage is gone at | 4.5 [3.8, 5.7] places | 5.8 [3.73, 20.8] countries |
| Nothing is left at | 20 [14, 32] places | 33.1 [13.9, 433] countries |
| R2 of the line | 0.98 | 0.932 |

## Pre-specified reading

**F1 CONFIRMED** (a new country beats a return visit when the archive has 3 countries). The advantage is below 0.01, too small to matter in practice.

**F2 CONFIRMED** (that advantage is larger with 3 than with 15 countries)

**F3 NOT CONFIRMED** (the camera rule: more than a third of the first advantage is left at 3, less than a third at 15)
