# mAP50 over all classes present on each farm's test trees (exploratory)

Same predictions and evaluator as the main results; the mean runs over every class with at least one
ground-truth box on the farm's test trees (scale_insect scored as psyllid), not only the core classes.

## Pahang

Classes present (boxes): algal_spot (1208), leaf_spot_blight (1123), leafhopper_damage (38), psyllid (217), psyllid_damage (257), web_blight (4), weevil_damage (32)
Core classes: algal_spot, leaf_spot_blight, leafhopper_damage, psyllid, psyllid_damage

| model | mAP50-core | mAP50-all |
|---|---|---|
| v0 | 0.303 | 0.318 |
| v0_1280 | 0.347 | 0.293 |

## Penang

Classes present (boxes): algal_spot (126), leaf_spot_blight (258), leafhopper_damage (2), psyllid (120), psyllid_damage (603), weevil_damage (29)
Core classes: algal_spot, leaf_spot_blight, psyllid, psyllid_damage

| model | mAP50-core | mAP50-all |
|---|---|---|
| v0 | 0.331 | 0.241 |
| v1 | 0.477 | 0.402 |
| v1_1280 | 0.498 | 0.386 |
| S1_s0 | 0.423 | 0.319 |
| S1_s1 | 0.409 | 0.321 |
| S1_s2 | 0.443 | 0.313 |
| R0_s1 | 0.310 | 0.217 |
| R0_s2 | 0.322 | 0.231 |

## Johor

Classes present (boxes): algal_spot (78), leaf_spot_blight (386), leafhopper_damage (2), pink_disease (1), psyllid (4), psyllid_damage (44), weevil_damage (1)
Core classes: algal_spot, leaf_spot_blight, psyllid_damage

| model | mAP50-core | mAP50-all |
|---|---|---|
| v0 | 0.322 | 0.282 |
| v1 | 0.496 | 0.366 |
| v2 | 0.592 | 0.361 |
| v2_1280 | 0.537 | 0.235 |
| S2_s0 | 0.461 | 0.344 |
| S2_s1 | 0.480 | 0.286 |
| S2_s2 | 0.548 | 0.387 |
| R1_s1 | 0.456 | 0.315 |
| R1_s2 | 0.414 | 0.255 |

## Labis

Classes present (boxes): algal_spot (1303), leaf_spot_blight (801), leafhopper_damage (53), psyllid (19), psyllid_damage (172), web_blight (1), weevil_damage (3)
Core classes: algal_spot, leaf_spot_blight, leafhopper_damage, psyllid, psyllid_damage

| model | mAP50-core | mAP50-all |
|---|---|---|
| v0 | 0.249 | 0.181 |
| v1 | 0.397 | 0.329 |
| v2 | 0.451 | 0.347 |
| v3 | 0.528 | 0.429 |
| v3_1280 | 0.495 | 0.367 |
| S3_s0 | 0.453 | 0.358 |
| S3_s1 | 0.454 | 0.342 |
| S3_s2 | 0.467 | 0.369 |
| R2_s1 | 0.430 | 0.332 |
| R2_s2 | 0.409 | 0.331 |

## H1 with all classes

| farm | older | newer | diff (core) | diff (all classes) |
|---|---|---|---|---|
| penang | v0 | v1 | +0.147 | +0.161 |
| johor | v1 | v2 | +0.096 | -0.005 |
| labis | v2 | v3 | +0.078 | +0.082 |

Pooled H1 difference with all classes: +0.079

## H3 with all classes

| farm | swap mean (core) | recipe mean (core) | diff (core) | swap mean (all) | recipe mean (all) | diff (all) |
|---|---|---|---|---|---|---|
| penang | 0.425 | 0.321 | +0.104 | 0.318 | 0.230 | +0.088 |
| johor | 0.496 | 0.455 | +0.041 | 0.339 | 0.312 | +0.027 |
| labis | 0.458 | 0.430 | +0.028 | 0.356 | 0.337 | +0.020 |

Classes with only a few boxes on a farm's test trees (for example 1-4 at Johor) make the all-class mean
noisy; that is why the prelock restricts the primary metric to core classes with at least 10 boxes.
