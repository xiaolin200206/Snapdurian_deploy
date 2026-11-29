# Per-tree differences (exploratory, not pre-registered)

mAP50-core computed on each test tree's photographs alone, with the farm's core classes (a class absent
from a tree is left out of that tree's mean). H1: newer minus older deployed model. H3: mean of the three
swap runs minus mean of the three recipe runs (deployed model plus two re-runs). Tests are exact one-sided
sign-flip tests on the per-tree differences; with n trees the smallest possible p is 1/2^n.
Leave-one-tree-out recomputes the farm-level difference (all photographs pooled) without each tree.

## Penang (v0 → v1)

| tree | photos | core boxes | v0 | v1 | H1 diff | H3 diff |
|---|---|---|---|---|---|---|
| 2 | 10 | 142 | 0.356 | 0.464 | +0.109 | -0.028 |
| 4 | 11 | 253 | 0.370 | 0.497 | +0.127 | +0.094 |
| 6 | 12 | 133 | 0.160 | 0.567 | +0.406 | +0.235 |
| 8 | 22 | 579 | 0.303 | 0.433 | +0.130 | +0.111 |

H1: 4/4 trees positive, mean +0.193, sign-flip p = 0.062 (smallest possible 0.062)
H3: 3/4 trees positive, mean +0.103, sign-flip p = 0.125
Leave-one-tree-out, farm-level H1: +0.129 to +0.159; H3: +0.091 to +0.115

## Johor (v1 → v2)

| tree | photos | core boxes | v1 | v2 | H1 diff | H3 diff |
|---|---|---|---|---|---|---|
| 2 | 10 | 42 | 0.604 | 0.565 | -0.039 | +0.001 |
| 4 | 18 | 142 | 0.497 | 0.543 | +0.045 | +0.038 |
| 6 | 14 | 71 | 0.519 | 0.346 | -0.173 | -0.042 |
| 8 | 22 | 164 | 0.496 | 0.639 | +0.142 | +0.121 |
| 10 | 13 | 89 | 0.624 | 0.707 | +0.083 | -0.020 |

H1: 3/5 trees positive, mean +0.012, sign-flip p = 0.406 (smallest possible 0.031)
H3: 3/5 trees positive, mean +0.020, sign-flip p = 0.344
Leave-one-tree-out, farm-level H1: +0.088 to +0.104; H3: +0.004 to +0.087

## Labis (v2 → v3)

| tree | photos | core boxes | v2 | v3 | H1 diff | H3 diff |
|---|---|---|---|---|---|---|
| 2 | 17 | 300 | 0.364 | 0.421 | +0.057 | +0.113 |
| 4 | 16 | 182 | 0.506 | 0.601 | +0.095 | +0.085 |
| 6 | 15 | 535 | 0.440 | 0.483 | +0.043 | -0.014 |
| 8 | 17 | 570 | 0.413 | 0.495 | +0.082 | +0.000 |
| 10 | 23 | 761 | 0.490 | 0.618 | +0.128 | +0.033 |

H1: 5/5 trees positive, mean +0.081, sign-flip p = 0.031 (smallest possible 0.031)
H3: 4/5 trees positive, mean +0.044, sign-flip p = 0.094
Leave-one-tree-out, farm-level H1: +0.067 to +0.089; H3: +0.018 to +0.039

**Pooled H1** over 14 test trees of three farms: 12 positive, mean +0.088, sign-flip p = 0.0062 (smallest possible 0.00006)
**Pooled H3** over 14 test trees of three farms: 10 positive, mean +0.052, sign-flip p = 0.0110 (smallest possible 0.00006)
