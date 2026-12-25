# Village wealth, vit

Design SHA-256: 32a1acf125710e680b29f73abc6256bcb274948919bd0aa4551a4d9128f5fd4f. 23 countries, 6000 draws. Outcome: Pearson r between predicted and measured wealth within a target country.

## Primary tests (97.5% intervals, because there are two; both intervals count)

| Quantity | Mean | Interval over target countries | Interval over countries in all roles | Targets above zero |
|---|---|---|---|---|
| P1: archive from 1 country, new country - return visit | +0.0319 | [+0.0280, +0.0358] | [+0.0113, +0.0524] | 23 of 23 |
| P2: that advantage, 1 - 12 countries | +0.0294 | [+0.0258, +0.0331] | [+0.0094, +0.0495] | 23 of 23 |

**P1 CONFIRMED**. The advantage is at least 0.01, the size set in advance as large enough to matter.

**P2 CONFIRMED**

The models of the primary tests learn differences within countries. The same with wealth as published:

| Quantity | Mean | Interval over target countries | Interval over countries in all roles | Targets above zero |
|---|---|---|---|---|
| archive from 1 country, new country - return visit | +0.0264 | [+0.0221, +0.0308] | [+0.0048, +0.0480] | 23 of 23 |
| that advantage, 1 - 12 countries | +0.0241 | [+0.0198, +0.0284] | [+0.0027, +0.0455] | 23 of 23 |

## The curve, models of differences within countries (95% intervals)

| Countries | r before | Gain, new country | Gain, return visit | New - return | Over target countries | Over countries in all roles | Above zero |
|---|---|---|---|---|---|---|---|
| 1 | 0.645 | +0.0402 | +0.0084 | +0.0319 | [+0.0285, +0.0352] | [+0.0141, +0.0496] | 23 of 23 |
| 2 | 0.678 | +0.0204 | +0.0085 | +0.0119 | [+0.0108, +0.0131] | [+0.0064, +0.0175] | 23 of 23 |
| 3 | 0.689 | +0.0160 | +0.0080 | +0.0080 | [+0.0071, +0.0090] | [+0.0042, +0.0118] | 23 of 23 |
| 5 | 0.700 | +0.0124 | +0.0077 | +0.0046 | [+0.0040, +0.0052] | [+0.0020, +0.0073] | 23 of 23 |
| 8 | 0.707 | +0.0106 | +0.0076 | +0.0030 | [+0.0025, +0.0035] | [+0.0016, +0.0044] | 23 of 23 |
| 12 | 0.711 | +0.0093 | +0.0069 | +0.0024 | [+0.0019, +0.0029] | [-0.0000, +0.0049] | 23 of 23 |

Straight line on log2(countries): -0.0075 per doubling, nothing left at 10 countries.

## The curve, models of wealth as published (95% intervals)

| Countries | r before | Gain, new country | Gain, return visit | New - return | Over target countries | Over countries in all roles | Above zero |
|---|---|---|---|---|---|---|---|
| 1 | 0.645 | +0.0348 | +0.0084 | +0.0264 | [+0.0227, +0.0302] | [+0.0078, +0.0450] | 23 of 23 |
| 2 | 0.672 | +0.0180 | +0.0084 | +0.0096 | [+0.0081, +0.0112] | [+0.0048, +0.0145] | 23 of 23 |
| 3 | 0.681 | +0.0151 | +0.0079 | +0.0071 | [+0.0059, +0.0084] | [+0.0036, +0.0107] | 23 of 23 |
| 5 | 0.692 | +0.0120 | +0.0075 | +0.0045 | [+0.0039, +0.0051] | [+0.0022, +0.0068] | 23 of 23 |
| 8 | 0.700 | +0.0103 | +0.0075 | +0.0028 | [+0.0023, +0.0033] | [+0.0008, +0.0048] | 23 of 23 |
| 12 | 0.705 | +0.0090 | +0.0067 | +0.0023 | [+0.0019, +0.0027] | [+0.0002, +0.0045] | 23 of 23 |

Straight line on log2(countries): -0.0061 per doubling, nothing left at 10 countries.

## Other outcomes (95% intervals)

| Quantity | Mean | Interval over target countries | Interval over countries in all roles | Targets above zero |
|---|---|---|---|---|
| differences within countries, 3 - 12 countries, as in the first satellite test (3 - 15) | +0.0056 | [+0.0050, +0.0061] | [+0.0017, +0.0095] | 23 of 23 |
| as published, urban villages: new - return at 1 country | +0.0294 | [+0.0231, +0.0356] | [+0.0109, +0.0479] | 23 of 23 |
| as published, urban villages: 1 - 12 countries | +0.0270 | [+0.0211, +0.0329] | [+0.0086, +0.0453] | 23 of 23 |
| as published, rural villages: new - return at 1 country | +0.0172 | [+0.0127, +0.0217] | [+0.0051, +0.0293] | 22 of 23 |
| as published, rural villages: 1 - 12 countries | +0.0148 | [+0.0104, +0.0192] | [+0.0033, +0.0263] | 22 of 23 |
| as published, error (RMSE; below zero = new country better): new - return at 1 country | -0.0374 | [-0.0438, -0.0309] | [-0.0509, -0.0238] | 0 of 23 |
| as published, error (RMSE; below zero = new country better): 1 - 12 countries | -0.0343 | [-0.0404, -0.0281] | [-0.0478, -0.0207] | 0 of 23 |

## Which new country? (archive from 3 countries; 95% intervals over target countries)

- Rank correlation between a new country's likeness to the target, from unlabelled images, and its gain: +0.3817 [+0.2770, +0.4864]
- Gain from the most similar new country, minus the average new country: +0.0176 [+0.0086, +0.0266]
