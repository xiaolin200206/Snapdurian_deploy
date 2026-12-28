# Hospitals, ViT-B/16

Design SHA-256: 3e7948b3ad31ab1c887ffc66f597284a1db8e5a4b32d9b15906cef1d0ce4d2da. Forecast SHA-256: aff05ab95b8fea89ad1eaf1f74a4e6edd05ef1644b55582d0be0924bb5b391d4. 18 cancers, 65 target hospitals.

## Registered tests (98.3% intervals; both count)

| Quantity | Forecast | Measured | Interval over cancers | Interval over hospitals | Cancers above zero |
|---|---|---|---|---|---|
| H1: archive of 1 hospital: 6 patients of a new hospital - 6 more of the known one | +0.0600 | +0.0563 | [+0.0333, +0.0793] | [+0.0449, +0.0681] | 18 of 18 |
| H2: that advantage, 1 - 8 hospitals | +0.0520 | +0.0518 | [+0.0278, +0.0758] | [+0.0388, +0.0655] | 18 of 18 |
| H3: 15 patients of 8 hospitals - 21 patients of 1 | +0.1012 | +0.0868 | [+0.0384, +0.1352] | [+0.0675, +0.1131] | 17 of 18 |

**H1 CONFIRMED** (t = 6.50, P = 5.4e-06)

**H2 CONFIRMED** (t = 5.74, P = 2.4e-05)

**H3 CONFIRMED** (t = 4.76, P = 0.00018)

## The curve (95% intervals)

| Hospitals | Recall before | Gain, new hospital: forecast | measured | Gain, return visit: forecast | measured | Advantage: forecast | measured | Over cancers | Over hospitals | Above zero |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.102 | +0.087 | +0.096 | +0.027 | +0.040 | +0.0600 | +0.0563 | [+0.0380, +0.0745] | [+0.0468, +0.0661] | 18 of 18 |
| 2 | 0.179 | +0.051 | +0.069 | +0.019 | +0.034 | +0.0320 | +0.0346 | [+0.0211, +0.0480] | [+0.0284, +0.0417] | 16 of 18 |
| 3 | 0.208 | +0.039 | +0.058 | +0.019 | +0.038 | +0.0200 | +0.0198 | [+0.0088, +0.0308] | [+0.0147, +0.0251] | 15 of 18 |
| 5 | 0.220 | +0.029 | +0.054 | +0.017 | +0.044 | +0.0120 | +0.0103 | [+0.0003, +0.0204] | [+0.0047, +0.0160] | 10 of 18 |
| 8 | 0.229 | +0.024 | +0.050 | +0.016 | +0.045 | +0.0080 | +0.0045 | [-0.0036, +0.0126] | [-0.0013, +0.0105] | 11 of 18 |
