# Village wealth, resnet50

Design SHA-256: 32a1acf125710e680b29f73abc6256bcb274948919bd0aa4551a4d9128f5fd4f. 23 countries, 6000 draws. Outcome: Pearson r between predicted and measured wealth within a target country.

## Primary tests (97.5% intervals, because there are two; both intervals count)

| Quantity | Mean | Interval over target countries | Interval over countries in all roles | Targets above zero |
|---|---|---|---|---|
| P1: archive from 1 country, new country - return visit | +0.0499 | [+0.0466, +0.0532] | [+0.0249, +0.0749] | 23 of 23 |
| P2: that advantage, 1 - 12 countries | +0.0474 | [+0.0443, +0.0506] | [+0.0212, +0.0736] | 23 of 23 |

**P1 CONFIRMED**. The advantage is at least 0.01, the size set in advance as large enough to matter.

**P2 CONFIRMED**

The models of the primary tests learn differences within countries. The same with wealth as published:

| Quantity | Mean | Interval over target countries | Interval over countries in all roles | Targets above zero |
|---|---|---|---|---|
| archive from 1 country, new country - return visit | +0.0424 | [+0.0389, +0.0460] | [+0.0152, +0.0696] | 23 of 23 |
| that advantage, 1 - 12 countries | +0.0395 | [+0.0361, +0.0429] | [+0.0109, +0.0680] | 23 of 23 |

## The curve, models of differences within countries (95% intervals)

| Countries | r before | Gain, new country | Gain, return visit | New - return | Over target countries | Over countries in all roles | Above zero |
|---|---|---|---|---|---|---|---|
| 1 | 0.519 | +0.0750 | +0.0251 | +0.0499 | [+0.0471, +0.0527] | [+0.0283, +0.0715] | 23 of 23 |
| 2 | 0.578 | +0.0384 | +0.0186 | +0.0198 | [+0.0184, +0.0212] | [+0.0136, +0.0260] | 23 of 23 |
| 3 | 0.597 | +0.0283 | +0.0162 | +0.0121 | [+0.0110, +0.0131] | [+0.0073, +0.0169] | 23 of 23 |
| 5 | 0.612 | +0.0214 | +0.0153 | +0.0062 | [+0.0055, +0.0068] | [+0.0037, +0.0087] | 23 of 23 |
| 8 | 0.620 | +0.0183 | +0.0143 | +0.0040 | [+0.0035, +0.0046] | [+0.0004, +0.0077] | 23 of 23 |
| 12 | 0.626 | +0.0158 | +0.0133 | +0.0025 | [+0.0020, +0.0029] | [-0.0021, +0.0071] | 23 of 23 |

Straight line on log2(countries): -0.0122 per doubling, nothing left at 9 countries.

## The curve, models of wealth as published (95% intervals)

| Countries | r before | Gain, new country | Gain, return visit | New - return | Over target countries | Over countries in all roles | Above zero |
|---|---|---|---|---|---|---|---|
| 1 | 0.519 | +0.0675 | +0.0251 | +0.0424 | [+0.0394, +0.0455] | [+0.0190, +0.0659] | 23 of 23 |
| 2 | 0.570 | +0.0359 | +0.0189 | +0.0170 | [+0.0154, +0.0187] | [+0.0105, +0.0236] | 23 of 23 |
| 3 | 0.586 | +0.0277 | +0.0168 | +0.0109 | [+0.0093, +0.0125] | [+0.0055, +0.0163] | 23 of 23 |
| 5 | 0.600 | +0.0227 | +0.0164 | +0.0063 | [+0.0055, +0.0072] | [+0.0035, +0.0091] | 23 of 23 |
| 8 | 0.610 | +0.0195 | +0.0155 | +0.0040 | [+0.0034, +0.0047] | [+0.0004, +0.0077] | 23 of 23 |
| 12 | 0.617 | +0.0174 | +0.0144 | +0.0030 | [+0.0024, +0.0036] | [-0.0024, +0.0083] | 23 of 23 |

Straight line on log2(countries): -0.0101 per doubling, nothing left at 10 countries.

## Other outcomes (95% intervals)

| Quantity | Mean | Interval over target countries | Interval over countries in all roles | Targets above zero |
|---|---|---|---|---|
| differences within countries, 3 - 12 countries, as in the first satellite test (3 - 15) | +0.0096 | [+0.0087, +0.0105] | [+0.0023, +0.0169] | 23 of 23 |
| as published, urban villages: new - return at 1 country | +0.0313 | [+0.0261, +0.0365] | [+0.0166, +0.0461] | 23 of 23 |
| as published, urban villages: 1 - 12 countries | +0.0290 | [+0.0239, +0.0342] | [+0.0129, +0.0452] | 23 of 23 |
| as published, rural villages: new - return at 1 country | +0.0263 | [+0.0220, +0.0305] | [+0.0142, +0.0383] | 23 of 23 |
| as published, rural villages: 1 - 12 countries | +0.0235 | [+0.0196, +0.0273] | [+0.0115, +0.0354] | 23 of 23 |
| as published, error (RMSE; below zero = new country better): new - return at 1 country | -0.0792 | [-0.0955, -0.0628] | [-0.1744, +0.0161] | 0 of 23 |
| as published, error (RMSE; below zero = new country better): 1 - 12 countries | -0.0742 | [-0.0904, -0.0580] | [-0.1691, +0.0207] | 0 of 23 |

## Which new country? (archive from 3 countries; 95% intervals over target countries)

- Rank correlation between a new country's likeness to the target, from unlabelled images, and its gain: +0.4274 [+0.3365, +0.5183]
- Gain from the most similar new country, minus the average new country: +0.0165 [+0.0090, +0.0239]
