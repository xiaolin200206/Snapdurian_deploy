# Value of a new-farm photo (exploratory, not pre-registered)

Repo commit 12f209c; recipe as prelock; 3 seeds per point; mAP50-core on locked test trees.
C(n): random subsets of the merged_v5 training split; C(1589) = v0, R0_s1, R0_s2.
F(k): C(1269) + k Pahang training images; F(320) = S1_s0, S1_s1, S1_s2.

## Penang

| point | images | mean | min–max over seeds |
|---|---|---|---|
| C(400) corpus only | 400 | 0.234 | 0.223–0.244 |
| C(800) corpus only | 800 | 0.281 | 0.265–0.295 |
| C(1269) corpus only | 1269 | 0.319 | 0.309–0.330 |
| C(1589) corpus only | 1589 | 0.321 | 0.310–0.331 |
| F(80) = C(1269) + 80 Pahang | 1349 | 0.362 | 0.352–0.373 |
| F(160) = C(1269) + 160 Pahang | 1429 | 0.401 | 0.394–0.404 |
| F(320) = C(1269) + 320 Pahang | 1589 | 0.425 | 0.409–0.443 |

## Johor

| point | images | mean | min–max over seeds |
|---|---|---|---|
| C(400) corpus only | 400 | 0.236 | 0.215–0.256 |
| C(800) corpus only | 800 | 0.252 | 0.226–0.278 |
| C(1269) corpus only | 1269 | 0.288 | 0.288–0.288 |
| C(1589) corpus only | 1589 | 0.303 | 0.287–0.322 |
| F(80) = C(1269) + 80 Pahang | 1349 | 0.355 | 0.323–0.373 |
| F(160) = C(1269) + 160 Pahang | 1429 | 0.427 | 0.407–0.465 |
| F(320) = C(1269) + 320 Pahang | 1589 | 0.509 | 0.494–0.531 |

## Labis

| point | images | mean | min–max over seeds |
|---|---|---|---|
| C(400) corpus only | 400 | 0.194 | 0.186–0.200 |
| C(800) corpus only | 800 | 0.210 | 0.198–0.222 |
| C(1269) corpus only | 1269 | 0.240 | 0.229–0.251 |
| C(1589) corpus only | 1589 | 0.242 | 0.228–0.250 |
| F(80) = C(1269) + 80 Pahang | 1349 | 0.324 | 0.319–0.329 |
| F(160) = C(1269) + 160 Pahang | 1429 | 0.376 | 0.373–0.379 |
| F(320) = C(1269) + 320 Pahang | 1589 | 0.408 | 0.396–0.416 |

## Reading

- The corpus curve is nearly flat from 1,269 to 1,589 images (+0.002, +0.015, +0.002, within seed variation).
- F(80), with 240 fewer images, beats C(1589) at all three farms; F(320) beats it by +0.104, +0.206, +0.166.
  So 80 Pahang photos are worth more than 320 corpus photos on three other farms.
- The notebook also prints a per-photo exchange rate and a log-fit extrapolation. Both divide by the near-zero
  C(1269)→C(1589) gain, so they are dominated by seed noise and are not reported in the paper.
- At Johor, S1 = F(320) (0.509) scores above v1 and its re-runs (1,589 corpus + Pahang; mean 0.455) and close to
  S2 (0.496): part of the step-2 swap gain there may come from a smaller corpus share rather than from the Penang images.
- Johor C(1269): the three seeds round to the same 0.288 (0.2883, 0.2878, 0.2877 in the .json); the models differ
  (hashes in field_photo_models.md), so this is a coincidence of close scores.
