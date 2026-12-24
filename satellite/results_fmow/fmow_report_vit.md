# Satellite images, vit

Design SHA-256: 7e0b3adc2772d5588c9cd40c623f2400eb5016dd2fe1370214085b7b7a2d62fa. 60 categories, 112 target countries.

## Primary tests (98.3% intervals, because there are three; both intervals count)

| Quantity | Mean | Interval over categories | Interval over countries | Categories above zero |
|---|---|---|---|---|
| F1: archive from 3 countries, new country - return visit | +0.0114 | [+0.0028, +0.0200] | [+0.0085, +0.0148] | 40 of 59 |
| F2: that advantage, 3 - 15 countries | +0.0136 | [+0.0039, +0.0232] | [+0.0094, +0.0172] | 39 of 55 |
| F3a: advantage at 3 countries - a third of that at 1 | +0.0088 | [+0.0012, +0.0163] | [+0.0059, +0.0120] | 40 of 58 |
| F3b: a third of the advantage at 1 - that at 15 countries | +0.0050 | [-0.0029, +0.0129] | [+0.0009, +0.0073] | 31 of 54 |

## The curve (95% intervals)

| Countries | Recall before | Gain, new country | Gain, return visit | New - return | Over categories | Over countries | Above zero |
|---|---|---|---|---|---|---|---|
| 1 | 0.048 | +0.027 | +0.018 | +0.0088 | [+0.0042, +0.0135] | [+0.0069, +0.0108] | 39 of 59 |
| 2 | 0.057 | +0.026 | +0.016 | +0.0107 | [+0.0056, +0.0159] | [+0.0091, +0.0126] | 48 of 58 |
| 3 | 0.073 | +0.028 | +0.016 | +0.0114 | [+0.0044, +0.0184] | [+0.0091, +0.0141] | 40 of 59 |
| 5 | 0.078 | +0.024 | +0.018 | +0.0054 | [-0.0001, +0.0110] | [+0.0027, +0.0084] | 42 of 59 |
| 8 | 0.080 | +0.022 | +0.020 | +0.0018 | [-0.0028, +0.0064] | [-0.0020, +0.0060] | 34 of 57 |
| 15 | 0.086 | +0.023 | +0.026 | -0.0023 | [-0.0089, +0.0043] | [-0.0044, +0.0015] | 30 of 55 |

## Line on log2(countries), 53 categories scored at every level (95% intervals over categories)

| | Camera traps | Satellite |
|---|---|---|
| Change per doubling | -0.022 | -0.0028 [-0.00443, -0.00147] |
| Half of the advantage is gone at | 4.5 [3.8, 5.7] places | 5.0 [3.51, 10.1] countries |
| Nothing is left at | 20 [14, 32] places | 25.2 [12.3, 102] countries |
| R2 of the line | 0.98 | 0.749 |

## Pre-specified reading

**F1 CONFIRMED** (a new country beats a return visit when the archive has 3 countries).

**F2 CONFIRMED** (that advantage is larger with 3 than with 15 countries)

**F3 NOT CONFIRMED** (the camera rule: more than a third of the first advantage is left at 3, less than a third at 15)
