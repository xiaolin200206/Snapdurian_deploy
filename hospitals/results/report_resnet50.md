# Hospitals, ResNet-50

Design SHA-256: 3e7948b3ad31ab1c887ffc66f597284a1db8e5a4b32d9b15906cef1d0ce4d2da. Forecast SHA-256: aff05ab95b8fea89ad1eaf1f74a4e6edd05ef1644b55582d0be0924bb5b391d4. 18 cancers, 65 target hospitals.

## Registered tests (98.3% intervals; both count)

| Quantity | Forecast | Measured | Interval over cancers | Interval over hospitals | Cancers above zero |
|---|---|---|---|---|---|
| H1: archive of 1 hospital: 6 patients of a new hospital - 6 more of the known one | +0.0369 | +0.0392 | [+0.0235, +0.0549] | [+0.0319, +0.0463] | 18 of 18 |
| H2: that advantage, 1 - 8 hospitals | +0.0320 | +0.0354 | [+0.0195, +0.0512] | [+0.0291, +0.0421] | 18 of 18 |
| H3: 15 patients of 8 hospitals - 21 patients of 1 | +0.0519 | +0.0398 | [+0.0135, +0.0662] | [+0.0272, +0.0540] | 17 of 18 |

**H1 CONFIRMED** (t = 6.64, P = 4.2e-06)

**H2 CONFIRMED** (t = 5.94, P = 1.6e-05)

**H3 CONFIRMED** (t = 4.01, P = 0.00091)

## The curve (95% intervals)

| Hospitals | Recall before | Gain, new hospital: forecast | measured | Gain, return visit: forecast | measured | Advantage: forecast | measured | Over cancers | Over hospitals | Above zero |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.112 | +0.064 | +0.078 | +0.027 | +0.039 | +0.0369 | +0.0392 | [+0.0268, +0.0517] | [+0.0337, +0.0451] | 18 of 18 |
| 2 | 0.153 | +0.042 | +0.068 | +0.022 | +0.046 | +0.0197 | +0.0225 | [+0.0145, +0.0305] | [+0.0175, +0.0281] | 17 of 18 |
| 3 | 0.172 | +0.034 | +0.061 | +0.022 | +0.049 | +0.0123 | +0.0120 | [+0.0043, +0.0197] | [+0.0072, +0.0171] | 14 of 18 |
| 5 | 0.183 | +0.028 | +0.057 | +0.021 | +0.050 | +0.0074 | +0.0067 | [-0.0007, +0.0140] | [+0.0022, +0.0119] | 9 of 18 |
| 8 | 0.191 | +0.025 | +0.053 | +0.020 | +0.049 | +0.0049 | +0.0039 | [-0.0029, +0.0107] | [-0.0009, +0.0093] | 9 of 18 |
