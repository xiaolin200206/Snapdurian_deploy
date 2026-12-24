# Few places against many places: results

Design SHA-256: 02efb8fbc058062a548eae12c6af23a3eea792abb989804561e6a9add86567f0. 8 animals, 67 target locations, 8 archives of each kind; 30 images per animal, 12 added.

## Primary tests (97.5% intervals; both must lie above zero)

| Quantity | Mean | Interval over animals | Interval over locations | Animals above zero |
|---|---|---|---|---|
| H3a: narrow archive, new place - same places | +0.0578 | [+0.0332, +0.0824] | [+0.0468, +0.0689] | 8 of 8 |
| H3b: that advantage, narrow - wide archive | +0.0568 | [+0.0367, +0.0769] | [+0.0471, +0.0665] | 8 of 8 |

## Behind them (95% intervals)

| Quantity | Mean | Interval over animals | Interval over locations | Animals above zero |
|---|---|---|---|---|
| narrow archive (3 places) + images from a new place | +0.1186 | [+0.0992, +0.1380] | [+0.1082, +0.1294] | 8 of 8 |
| narrow archive + images from its places | +0.0608 | [+0.0490, +0.0725] | [+0.0543, +0.0677] | 8 of 8 |
| wide archive + the same images from a new place | +0.0726 | [+0.0536, +0.0916] | [+0.0642, +0.0813] | 8 of 8 |
| wide archive + the same images from those 3 places | +0.0715 | [+0.0551, +0.0880] | [+0.0635, +0.0796] | 8 of 8 |
| wide archive, new place - same places | +0.0010 | [-0.0208, +0.0228] | [-0.0057, +0.0085] | 4 of 8 |
| gain from a new place, narrow - wide archive | +0.0460 | [+0.0230, +0.0691] | [+0.0365, +0.0558] | 8 of 8 |
| recall before adding, wide - narrow archive | +0.1550 | [+0.1068, +0.2033] | [+0.1286, +0.1818] | 8 of 8 |

Recall before adding: narrow 0.299, wide 0.454.
H3a with any one animal left out: +0.0531 to +0.0634.
H3b with any one animal left out: +0.0519 to +0.0605.

## By animal

| Animal | Places, wide archive | Targets | Narrow: new | Narrow: same | Wide: new | Wide: same | H3a | H3b |
|---|---|---|---|---|---|---|---|---|
| 24 | 15 | 23 | +0.159 | +0.080 | +0.086 | +0.071 | +0.079 | +0.064 |
| 32 | 15 | 13 | +0.108 | +0.055 | +0.081 | +0.082 | +0.053 | +0.053 |
| 36 | 15 | 22 | +0.130 | +0.040 | +0.038 | +0.039 | +0.091 | +0.091 |
| 48 | 15 | 15 | +0.103 | +0.045 | +0.102 | +0.079 | +0.058 | +0.035 |
| 49 | 15 | 12 | +0.092 | +0.073 | +0.053 | +0.095 | +0.019 | +0.061 |
| 52 | 15 | 25 | +0.103 | +0.059 | +0.063 | +0.092 | +0.044 | +0.073 |
| 115 | 9 | 10 | +0.110 | +0.072 | +0.059 | +0.051 | +0.038 | +0.031 |
| 116 | 8 | 15 | +0.143 | +0.062 | +0.098 | +0.062 | +0.081 | +0.045 |

## Pre-specified reading

**H3a CONFIRMED: when the archive shows an animal at three places, a new place is worth more than more images from those places.**

**H3b CONFIRMED: this advantage is larger for the narrow archive than for the wide one, at equal image counts.**
