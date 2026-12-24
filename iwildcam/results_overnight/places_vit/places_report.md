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
