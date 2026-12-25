# Few places against many places: results

Design SHA-256: 02efb8fbc058062a548eae12c6af23a3eea792abb989804561e6a9add86567f0. 8 animals, 67 target locations, 8 archives of each kind; 30 images per animal, 12 added.

## Primary tests (97.5% intervals; both must lie above zero)

| Quantity | Mean | Interval over animals | Interval over locations | Animals above zero |
|---|---|---|---|---|
| H3a: narrow archive, new place - same places | +0.0543 | [+0.0328, +0.0758] | [+0.0416, +0.0678] | 8 of 8 |
| H3b: that advantage, narrow - wide archive | +0.0591 | [+0.0346, +0.0836] | [+0.0454, +0.0742] | 8 of 8 |

## Behind them (95% intervals)

| Quantity | Mean | Interval over animals | Interval over locations | Animals above zero |
|---|---|---|---|---|
| narrow archive (3 places) + images from a new place | +0.0947 | [+0.0571, +0.1324] | [+0.0804, +0.1096] | 8 of 8 |
| narrow archive + images from its places | +0.0404 | [+0.0102, +0.0706] | [+0.0265, +0.0545] | 7 of 8 |
| wide archive + the same images from a new place | +0.0489 | [+0.0194, +0.0784] | [+0.0374, +0.0610] | 8 of 8 |
| wide archive + the same images from those 3 places | +0.0536 | [+0.0306, +0.0767] | [+0.0400, +0.0693] | 8 of 8 |
| wide archive, new place - same places | -0.0048 | [-0.0249, +0.0154] | [-0.0150, +0.0051] | 3 of 8 |
| gain from a new place, narrow - wide archive | +0.0458 | [+0.0154, +0.0763] | [+0.0272, +0.0632] | 7 of 8 |
| recall before adding, wide - narrow archive | +0.2097 | [+0.1515, +0.2679] | [+0.1765, +0.2405] | 8 of 8 |

Recall before adding: narrow 0.291, wide 0.501.
H3a with any one animal left out: +0.0494 to +0.0584.
H3b with any one animal left out: +0.0544 to +0.0623.

## By animal

| Animal | Places, wide archive | Targets | Narrow: new | Narrow: same | Wide: new | Wide: same | H3a | H3b |
|---|---|---|---|---|---|---|---|---|
| 24 | 15 | 23 | +0.114 | +0.047 | +0.090 | +0.063 | +0.067 | +0.040 |
| 32 | 15 | 13 | +0.180 | +0.091 | +0.105 | +0.108 | +0.089 | +0.092 |
| 36 | 15 | 22 | +0.078 | +0.026 | +0.005 | +0.014 | +0.052 | +0.062 |
| 48 | 15 | 15 | +0.100 | +0.075 | +0.026 | +0.039 | +0.026 | +0.039 |
| 49 | 15 | 12 | +0.096 | +0.064 | +0.021 | +0.065 | +0.032 | +0.076 |
| 52 | 15 | 25 | +0.082 | +0.015 | +0.036 | +0.060 | +0.067 | +0.091 |
| 115 | 9 | 10 | +0.017 | -0.020 | +0.041 | +0.040 | +0.037 | +0.037 |
| 116 | 8 | 15 | +0.090 | +0.026 | +0.068 | +0.040 | +0.064 | +0.036 |

## Pre-specified reading

**H3a CONFIRMED: when the archive shows an animal at three places, a new place is worth more than more images from those places.**

**H3b CONFIRMED: this advantage is larger for the narrow archive than for the wide one, at equal image counts.**

## The account of the paper, by the rule fixed in PLAN.md

B from the two archives alone: 0.8414 (recall 0.291 and 0.501).

| Archive | Predicted advantage of the new place | Measured |
|---|---|---|
| narrow | +0.0687 | +0.0543 |
| wide | -0.0153 | -0.0048 |
