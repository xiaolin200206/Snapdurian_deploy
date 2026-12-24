# Robustness checks

Design SHA-256: dafd97d169f119f902d850573e731c74d083824888345c469805de083dbe994b.

The repeated ResNet-50 run gives the same answer as the registered run for 100.00% of the predictions.


---

# REPEATED WITH ViT-B/16: places_vit

# Few places against many places: results

Design SHA-256: 02efb8fbc058062a548eae12c6af23a3eea792abb989804561e6a9add86567f0. 8 animals, 67 target locations, 8 archives of each kind; 30 images per animal, 12 added.

## Primary tests (97.5% intervals; both must lie above zero)

| Quantity | Mean | Interval over animals | Interval over locations | Animals above zero |
|---|---|---|---|---|
| H3a: narrow archive, new place - same places | +0.0327 | [+0.0146, +0.0508] | [+0.0269, +0.0388] | 8 of 8 |
| H3b: that advantage, narrow - wide archive | +0.0357 | [+0.0190, +0.0524] | [+0.0304, +0.0410] | 8 of 8 |

## Behind them (95% intervals)

| Quantity | Mean | Interval over animals | Interval over locations | Animals above zero |
|---|---|---|---|---|
| narrow archive (3 places) + images from a new place | +0.0744 | [+0.0479, +0.1008] | [+0.0680, +0.0807] | 8 of 8 |
| narrow archive + images from its places | +0.0417 | [+0.0276, +0.0557] | [+0.0376, +0.0457] | 8 of 8 |
| wide archive + the same images from a new place | +0.0377 | [+0.0222, +0.0533] | [+0.0335, +0.0420] | 8 of 8 |
| wide archive + the same images from those 3 places | +0.0407 | [+0.0299, +0.0515] | [+0.0358, +0.0459] | 8 of 8 |
| wide archive, new place - same places | -0.0030 | [-0.0114, +0.0054] | [-0.0074, +0.0012] | 3 of 8 |
| gain from a new place, narrow - wide archive | +0.0366 | [+0.0203, +0.0530] | [+0.0319, +0.0415] | 8 of 8 |
| recall before adding, wide - narrow archive | +0.0917 | [+0.0622, +0.1212] | [+0.0784, +0.1052] | 8 of 8 |

Recall before adding: narrow 0.495, wide 0.587.
H3a with any one animal left out: +0.0295 to +0.0362.
H3b with any one animal left out: +0.0315 to +0.0384.

## By animal

| Animal | Places, wide archive | Targets | Narrow: new | Narrow: same | Wide: new | Wide: same | H3a | H3b |
|---|---|---|---|---|---|---|---|---|
| 24 | 15 | 23 | +0.065 | +0.041 | +0.037 | +0.035 | +0.024 | +0.023 |
| 32 | 15 | 13 | +0.033 | +0.019 | +0.023 | +0.026 | +0.014 | +0.017 |
| 36 | 15 | 22 | +0.086 | +0.037 | +0.020 | +0.036 | +0.049 | +0.065 |
| 48 | 15 | 15 | +0.095 | +0.065 | +0.044 | +0.059 | +0.030 | +0.044 |
| 49 | 15 | 12 | +0.036 | +0.028 | +0.015 | +0.026 | +0.008 | +0.019 |
| 52 | 15 | 25 | +0.056 | +0.029 | +0.036 | +0.037 | +0.027 | +0.028 |
| 115 | 9 | 10 | +0.111 | +0.058 | +0.063 | +0.054 | +0.053 | +0.045 |
| 116 | 8 | 15 | +0.113 | +0.057 | +0.064 | +0.053 | +0.055 | +0.044 |

## Pre-specified reading

**H3a CONFIRMED: when the archive shows an animal at three places, a new place is worth more than more images from those places.**

**H3b CONFIRMED: this advantage is larger for the narrow archive than for the wide one, at equal image counts.**



---

# REPEATED WITH ViT-B/16: curve_vit

# Calibration: worth of one visit by the number of places in the archive

Design SHA-256: ca3c2a0889884b32c3a108c8cc5b410c238994559d63c0523a518cef9e147b5d. Each animal counts once. +/- is the standard error over animals.

## Animals that have every level (6: [24, 32, 36, 48, 49, 52])

| Places | Animals | Recall before | New place | Return visit | New - return | Animals above zero |
|---|---|---|---|---|---|---|
| 1 | 6 | 0.355 | +0.120 +/- 0.014 | +0.017 +/- 0.003 | +0.103 +/- 0.012 | 6 |
| 2 | 6 | 0.467 | +0.082 +/- 0.009 | +0.023 +/- 0.005 | +0.059 +/- 0.007 | 6 |
| 3 | 6 | 0.518 | +0.060 +/- 0.012 | +0.022 +/- 0.005 | +0.039 +/- 0.008 | 6 |
| 5 | 6 | 0.543 | +0.054 +/- 0.012 | +0.030 +/- 0.006 | +0.024 +/- 0.008 | 5 |
| 8 | 6 | 0.590 | +0.037 +/- 0.009 | +0.027 +/- 0.004 | +0.010 +/- 0.006 | 4 |
| 15 | 6 | 0.615 | +0.031 +/- 0.006 | +0.027 +/- 0.005 | +0.004 +/- 0.004 | 4 |

## All animals, levels differ in animals

| Places | Animals | Recall before | New place | Return visit | New - return | Animals above zero |
|---|---|---|---|---|---|---|
| 1 | 7 | 0.327 | +0.124 +/- 0.013 | +0.020 +/- 0.004 | +0.104 +/- 0.011 | 7 |
| 2 | 8 | 0.453 | +0.092 +/- 0.010 | +0.034 +/- 0.009 | +0.058 +/- 0.005 | 8 |
| 3 | 8 | 0.491 | +0.071 +/- 0.012 | +0.029 +/- 0.007 | +0.042 +/- 0.006 | 8 |
| 5 | 8 | 0.529 | +0.060 +/- 0.010 | +0.033 +/- 0.005 | +0.027 +/- 0.006 | 7 |
| 8 | 8 | 0.570 | +0.048 +/- 0.009 | +0.034 +/- 0.006 | +0.014 +/- 0.006 | 6 |
| 15 | 6 | 0.615 | +0.031 +/- 0.006 | +0.027 +/- 0.005 | +0.004 +/- 0.004 | 4 |

## New - return, by animal

| Animal | 1 | 2 | 3 | 5 | 8 | 15 |
|---|---|---|---|---|---|---|
| 24 | +0.077 | +0.077 | +0.044 | +0.018 | +0.020 | +0.013 |
| 32 | +0.110 | +0.043 | +0.022 | +0.020 | +0.006 | +0.008 |
| 36 | +0.130 | +0.056 | +0.049 | +0.041 | -0.002 | -0.012 |
| 48 | +0.113 | +0.077 | +0.068 | +0.053 | +0.038 | +0.008 |
| 49 | +0.056 | +0.038 | +0.017 | +0.015 | -0.001 | -0.001 |
| 52 | +0.132 | +0.064 | +0.032 | -0.002 | +0.001 | +0.007 |
| 115 |  | +0.053 | +0.054 | +0.044 | +0.045 |  |
| 116 | +0.109 | +0.052 | +0.054 | +0.026 | +0.006 |  |


---

## False alarms, places_resnet50

| Archive | Added | Recall | False alarms per 1,000 other images | F1 at the natural mix |
|---|---|---|---|---|
| 3 places | nothing | 0.299 | 2.09 | 0.410 |
| 3 places | new place | 0.418 | 3.56 | 0.517 |
| 3 places | same places | 0.361 | 2.79 | 0.467 |
| many places | nothing | 0.453 | 2.78 | 0.565 |
| many places | new place | 0.525 | 3.98 | 0.611 |
| many places | same places | 0.525 | 3.51 | 0.616 |

- recall: new - same with 3 places +0.057 +/- 0.008, above zero for 8 of 8
- recall: that difference, 3 places - many places +0.057 +/- 0.007, above zero for 8 of 8
- alarm: new - same with 3 places +0.767 per 1,000 +/- 0.202, above zero for 8 of 8
- alarm: that difference, 3 places - many places +0.305 per 1,000 +/- 0.149, above zero for 5 of 8
- f1: new - same with 3 places +0.050 +/- 0.011, above zero for 8 of 8
- f1: that difference, 3 places - many places +0.055 +/- 0.009, above zero for 8 of 8

## False alarms, places_vit

| Archive | Added | Recall | False alarms per 1,000 other images | F1 at the natural mix |
|---|---|---|---|---|
| 3 places | nothing | 0.498 | 2.26 | 0.614 |
| 3 places | new place | 0.572 | 3.31 | 0.664 |
| 3 places | same places | 0.540 | 2.83 | 0.645 |
| many places | nothing | 0.588 | 3.52 | 0.671 |
| many places | new place | 0.626 | 4.40 | 0.686 |
| many places | same places | 0.629 | 4.12 | 0.692 |

- recall: new - same with 3 places +0.032 +/- 0.006, above zero for 8 of 8
- recall: that difference, 3 places - many places +0.036 +/- 0.006, above zero for 8 of 8
- alarm: new - same with 3 places +0.478 per 1,000 +/- 0.126, above zero for 8 of 8
- alarm: that difference, 3 places - many places +0.197 per 1,000 +/- 0.070, above zero for 7 of 8
- f1: new - same with 3 places +0.020 +/- 0.006, above zero for 8 of 8
- f1: that difference, 3 places - many places +0.026 +/- 0.006, above zero for 8 of 8
