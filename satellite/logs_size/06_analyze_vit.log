# Archive size, satellite images, vit

Design SHA-256: f3262e66e739a21e1c6d171d1842b8f25c6363be49871db6a3339bb5f71296a9. 48 categories, 108 target countries.

## Primary tests, archive with 90 images per category (97.5% intervals, because there are two; both intervals count)

| Quantity | Mean | Interval over categories | Interval over countries | Categories above zero |
|---|---|---|---|---|
| S1: archive from 3 countries, new country - return visit | +0.0051 | [+0.0024, +0.0078] | [+0.0032, +0.0071] | 33 of 48 |
| S2: that advantage, 3 - 15 countries | +0.0031 | [-0.0001, +0.0063] | [+0.0009, +0.0053] | 27 of 48 |

**S1 CONFIRMED**. The advantage is below 0.01, the size set in advance as large enough to matter.

**S2 NOT CONFIRMED**

## All categories: 48 (95% intervals)

| Images | Countries | Recall before | New - return | Over categories | Over countries | Above zero |
|---|---|---|---|---|---|---|
| 30 | 2 | 0.074 | +0.0091 | [+0.0041, +0.0141] | [+0.0062, +0.0117] | 32 of 48 |
| 30 | 3 | 0.073 | +0.0066 | [+0.0023, +0.0109] | [+0.0034, +0.0093] | 34 of 48 |
| 30 | 5 | 0.080 | +0.0021 | [-0.0009, +0.0050] | [-0.0006, +0.0048] | 25 of 48 |
| 30 | 8 | 0.085 | +0.0032 | [+0.0008, +0.0057] | [+0.0012, +0.0053] | 31 of 48 |
| 30 | 15 | 0.085 | -0.0004 | [-0.0034, +0.0025] | [-0.0027, +0.0015] | 21 of 48 |
| 90 | 2 | 0.156 | +0.0077 | [+0.0037, +0.0117] | [+0.0059, +0.0097] | 32 of 48 |
| 90 | 3 | 0.167 | +0.0051 | [+0.0027, +0.0075] | [+0.0034, +0.0068] | 33 of 48 |
| 90 | 5 | 0.180 | +0.0042 | [+0.0018, +0.0066] | [+0.0019, +0.0063] | 31 of 48 |
| 90 | 8 | 0.188 | +0.0034 | [+0.0009, +0.0059] | [+0.0015, +0.0054] | 31 of 48 |
| 90 | 15 | 0.189 | +0.0020 | [-0.0010, +0.0051] | [-0.0004, +0.0043] | 28 of 48 |

| Images | Change per doubling of countries | Nothing is left at | Left at 8 | Left at 15 |
|---|---|---|---|---|
| 30 | -0.0031 [-0.00512, -0.00148] | 13 [7.77, 29.7] countries | 0.41 [0.152, 0.698] | -0.06 [-0.567, 0.296] |
| 90 | -0.0018 [-0.00322, -0.000562] | 30 [12.6, 1.01e+03] countries | 0.53 [0.193, 0.959] | 0.32 [-0.105, 0.799] |

Share left, 90 - 30 images: at 8 countries +0.11 [-0.306, 0.582], at 15 countries +0.38 [0.038, 0.86].

## Categories that the model can recognise (mean recall before adding, 90 images, at least 0.1): 21 (95% intervals)

| Images | Countries | Recall before | New - return | Over categories | Over countries | Above zero |
|---|---|---|---|---|---|---|
| 30 | 2 | 0.162 | +0.0178 | [+0.0077, +0.0279] | [+0.0113, +0.0233] | 19 of 21 |
| 30 | 3 | 0.161 | +0.0137 | [+0.0046, +0.0228] | [+0.0065, +0.0197] | 18 of 21 |
| 30 | 5 | 0.179 | +0.0033 | [-0.0032, +0.0098] | [-0.0028, +0.0087] | 13 of 21 |
| 30 | 8 | 0.188 | +0.0049 | [-0.0004, +0.0102] | [+0.0009, +0.0086] | 15 of 21 |
| 30 | 15 | 0.191 | -0.0010 | [-0.0078, +0.0057] | [-0.0058, +0.0028] | 9 of 21 |
| 90 | 2 | 0.313 | +0.0141 | [+0.0065, +0.0216] | [+0.0110, +0.0172] | 18 of 21 |
| 90 | 3 | 0.335 | +0.0082 | [+0.0035, +0.0128] | [+0.0054, +0.0112] | 17 of 21 |
| 90 | 5 | 0.357 | +0.0061 | [+0.0011, +0.0110] | [+0.0016, +0.0096] | 13 of 21 |
| 90 | 8 | 0.376 | +0.0056 | [+0.0006, +0.0106] | [+0.0035, +0.0078] | 17 of 21 |
| 90 | 15 | 0.380 | +0.0033 | [-0.0037, +0.0103] | [-0.0010, +0.0065] | 12 of 21 |

| Images | Change per doubling of countries | Nothing is left at | Left at 8 | Left at 15 |
|---|---|---|---|---|
| 30 | -0.0064 [-0.0102, -0.00326] | 12 [6.82, 27.4] countries | 0.31 [0.00713, 0.542] | -0.07 [-0.669, 0.322] |
| 90 | -0.0032 [-0.006, -0.00078] | 25 [10.1, 2.3e+03] countries | 0.50 [0.141, 0.974] | 0.30 [-0.246, 0.901] |

Share left, 90 - 30 images: at 8 countries +0.19 [-0.214, 0.709], at 15 countries +0.36 [-0.00276, 0.939].

