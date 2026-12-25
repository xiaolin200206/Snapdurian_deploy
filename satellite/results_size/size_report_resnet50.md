# Archive size, satellite images, resnet50

Design SHA-256: f3262e66e739a21e1c6d171d1842b8f25c6363be49871db6a3339bb5f71296a9. 48 categories, 108 target countries.

## Primary tests, archive with 90 images per category (97.5% intervals, because there are two; both intervals count)

| Quantity | Mean | Interval over categories | Interval over countries | Categories above zero |
|---|---|---|---|---|
| S1: archive from 3 countries, new country - return visit | +0.0048 | [+0.0017, +0.0080] | [+0.0028, +0.0070] | 32 of 48 |
| S2: that advantage, 3 - 15 countries | +0.0052 | [+0.0019, +0.0086] | [+0.0029, +0.0077] | 32 of 48 |

**S1 CONFIRMED**. The advantage is below 0.01, the size set in advance as large enough to matter.

**S2 CONFIRMED**

## All categories: 48 (95% intervals)

| Images | Countries | Recall before | New - return | Over categories | Over countries | Above zero |
|---|---|---|---|---|---|---|
| 30 | 2 | 0.045 | +0.0056 | [+0.0014, +0.0098] | [+0.0025, +0.0082] | 27 of 48 |
| 30 | 3 | 0.047 | +0.0053 | [+0.0019, +0.0088] | [+0.0024, +0.0078] | 26 of 48 |
| 30 | 5 | 0.054 | +0.0045 | [+0.0009, +0.0080] | [+0.0013, +0.0072] | 32 of 48 |
| 30 | 8 | 0.052 | +0.0022 | [-0.0011, +0.0054] | [-0.0004, +0.0044] | 21 of 48 |
| 30 | 15 | 0.054 | +0.0009 | [-0.0018, +0.0037] | [-0.0014, +0.0028] | 20 of 48 |
| 90 | 2 | 0.132 | +0.0070 | [+0.0035, +0.0105] | [+0.0046, +0.0091] | 37 of 48 |
| 90 | 3 | 0.145 | +0.0048 | [+0.0021, +0.0076] | [+0.0030, +0.0067] | 32 of 48 |
| 90 | 5 | 0.156 | +0.0032 | [+0.0005, +0.0059] | [+0.0010, +0.0051] | 28 of 48 |
| 90 | 8 | 0.164 | +0.0008 | [-0.0015, +0.0030] | [-0.0011, +0.0029] | 23 of 48 |
| 90 | 15 | 0.166 | -0.0004 | [-0.0022, +0.0015] | [-0.0023, +0.0015] | 21 of 48 |

| Images | Change per doubling of countries | Nothing is left at | Left at 8 | Left at 15 |
|---|---|---|---|---|
| 30 | -0.0017 [-0.00311, -0.000511] | 23 [8.77, 297] countries | 0.40 [-0.236, 0.804] | 0.17 [-0.413, 0.708] |
| 90 | -0.0026 [-0.00381, -0.00152] | 12 [7.39, 20.5] countries | 0.13 [-0.323, 0.458] | -0.06 [-0.501, 0.222] |

Share left, 90 - 30 images: at 8 countries -0.27 [-0.728, 0.37], at 15 countries -0.23 [-0.745, 0.249].

## Categories that the model can recognise (mean recall before adding, 90 images, at least 0.1): 19 (95% intervals)

| Images | Countries | Recall before | New - return | Over categories | Over countries | Above zero |
|---|---|---|---|---|---|---|
| 30 | 2 | 0.110 | +0.0134 | [+0.0034, +0.0233] | [+0.0051, +0.0202] | 16 of 19 |
| 30 | 3 | 0.115 | +0.0128 | [+0.0052, +0.0205] | [+0.0054, +0.0188] | 13 of 19 |
| 30 | 5 | 0.135 | +0.0105 | [+0.0019, +0.0190] | [+0.0023, +0.0173] | 14 of 19 |
| 30 | 8 | 0.128 | +0.0054 | [-0.0029, +0.0137] | [-0.0008, +0.0107] | 8 of 19 |
| 30 | 15 | 0.135 | +0.0022 | [-0.0051, +0.0094] | [-0.0034, +0.0064] | 9 of 19 |
| 90 | 2 | 0.286 | +0.0135 | [+0.0059, +0.0212] | [+0.0086, +0.0178] | 16 of 19 |
| 90 | 3 | 0.319 | +0.0095 | [+0.0038, +0.0152] | [+0.0057, +0.0133] | 15 of 19 |
| 90 | 5 | 0.343 | +0.0079 | [+0.0021, +0.0137] | [+0.0031, +0.0120] | 14 of 19 |
| 90 | 8 | 0.361 | +0.0020 | [-0.0029, +0.0070] | [-0.0012, +0.0059] | 11 of 19 |
| 90 | 15 | 0.371 | +0.0001 | [-0.0037, +0.0040] | [-0.0034, +0.0037] | 10 of 19 |

| Images | Change per doubling of countries | Nothing is left at | Left at 8 | Left at 15 |
|---|---|---|---|---|
| 30 | -0.0042 [-0.00722, -0.00118] | 23 [8.67, 479] countries | 0.41 [-0.217, 0.825] | 0.17 [-0.438, 0.711] |
| 90 | -0.0047 [-0.00713, -0.00253] | 14 [8.11, 28.4] countries | 0.18 [-0.3, 0.567] | 0.01 [-0.392, 0.305] |

Share left, 90 - 30 images: at 8 countries -0.24 [-0.669, 0.417], at 15 countries -0.15 [-0.579, 0.328].

