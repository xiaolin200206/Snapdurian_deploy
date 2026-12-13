# iWildCam site-pair extension: results

Pool: 30 locations (61 eligible); ordered pairs: 870. Design SHA-256: 35236819993a0eccb5ab8f4bd855e3bfeb8b470911ecd04fcbb4e63115ea1326.

## Metric: covered core species

- Mean effect over 870 pairs: +0.0118 (95% two-way cluster bootstrap +0.0063 to +0.0181)
- Pairs with a positive effect: 482 of 870 (55%)
- Targets whose mean effect over sources is positive: 23 of 30

| Predictor (standardized) | Coefficient, target fixed effects [95%] | Spearman rho |
|---|---|---|
| overlap | +0.0121 [+0.0081, +0.0174] | +0.52 |
| visual_similarity | -0.0008 [-0.0060, +0.0045] | +0.42 |
| novelty | -0.0000 [-0.0027, +0.0042] | -0.14 |
| n_species_s | +0.0022 [-0.0015, +0.0070] | +0.28 |

| Site-selection rule | Mean effect over targets [95%] | Difference from random [95%] |
|---|---|---|
| random | +0.0118 [+0.0076, +0.0161] | +0.0000 [+0.0000, +0.0000] |
| overlap | +0.0342 [+0.0226, +0.0461] | +0.0224 [+0.0134, +0.0325] |
| visual_similarity | +0.0247 [+0.0089, +0.0396] | +0.0129 [-0.0015, +0.0272] |
| novelty | -0.0019 [-0.0035, -0.0003] | -0.0137 [-0.0174, -0.0100] |
| oracle | +0.0654 [+0.0517, +0.0781] | +0.0536 [+0.0425, +0.0648] |

## Metric: all core species

- Mean effect over 870 pairs: +0.0109 (95% two-way cluster bootstrap +0.0059 to +0.0170)
- Pairs with a positive effect: 485 of 870 (56%)
- Targets whose mean effect over sources is positive: 23 of 30

| Predictor (standardized) | Coefficient, target fixed effects [95%] | Spearman rho |
|---|---|---|
| overlap | +0.0117 [+0.0078, +0.0166] | +0.53 |
| visual_similarity | -0.0008 [-0.0053, +0.0043] | +0.44 |
| novelty | +0.0002 [-0.0024, +0.0046] | -0.14 |
| n_species_s | +0.0018 [-0.0017, +0.0060] | +0.29 |

| Site-selection rule | Mean effect over targets [95%] | Difference from random [95%] |
|---|---|---|
| random | +0.0109 [+0.0073, +0.0148] | +0.0000 [+0.0000, +0.0000] |
| overlap | +0.0308 [+0.0204, +0.0416] | +0.0198 [+0.0115, +0.0283] |
| visual_similarity | +0.0248 [+0.0118, +0.0374] | +0.0138 [+0.0023, +0.0248] |
| novelty | -0.0017 [-0.0032, -0.0002] | -0.0127 [-0.0161, -0.0095] |
| oracle | +0.0626 [+0.0491, +0.0756] | +0.0516 [+0.0407, +0.0625] |
