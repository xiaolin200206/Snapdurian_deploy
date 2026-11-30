# Public-only replication (exploratory, not pre-registered)

Trained only on the public farm data (no merged_v5), prelock recipe, final epoch (no model selection), 3 seeds; repo commit b8898e8. mAP50-core on the locked test trees.
M1 = Pahang (320); M2 = + Penang (429); M3 = + Johor (620). S2 = M1's size with 109 Pahang images replaced by the 109 Penang images; S3 = M2's size with 191 Pahang/Penang images replaced by the 191 Johor images.

## Scores (3-seed mean, min–max)

| test farm | model | train images | mAP50-core | seeds |
|---|---|---|---|---|
| penang | M1 | 320 | 0.358 | 0.346–0.365 |
| johor | M1 | 320 | 0.391 | 0.358–0.415 |
| johor | M2 | 429 | 0.470 | 0.458–0.485 |
| johor | S2 | 320 | 0.438 | 0.426–0.446 |
| labis | M1 | 320 | 0.315 | 0.308–0.323 |
| labis | M2 | 429 | 0.344 | 0.337–0.348 |
| labis | M3 | 620 | 0.357 | 0.342–0.367 |
| labis | S2 | 320 | 0.347 | 0.341–0.350 |
| labis | S3 | 429 | 0.308 | 0.302–0.318 |

## Comparisons

| question | test farm | comparison | diff (3-seed means) | trees positive | sign-flip p |
|---|---|---|---|---|---|
| H1 | johor | M2 − M1 | +0.079 | 5/5 | 0.031 |
| H1 | labis | M3 − M2 | +0.013 | 4/5 | 0.094 |
| new farm vs more of visited farms | johor | S2 − M1 | +0.047 | 5/5 | 0.031 |
| new farm vs more of visited farms | labis | S2 − M1 | +0.031 | 4/5 | 0.062 |
| new farm vs more of visited farms | labis | S3 − M2 | -0.035 | 0/5 | 1.000 |

## For reference: the paper's models (with the private corpus) on the same test trees

- Johor: v2 0.592, v1 0.496; public M2 0.470
- Labis: v3 0.528, v2 0.451; public M3 0.357
- v0 (corpus only, 1,589 images): Penang 0.331, Johor 0.322, Labis 0.249; public M1 (320 Pahang images) 0.358, 0.391, 0.315

Test labels at Johor and Labis were corrected from v2's and v3's pre-labels (models trained with the corpus); none of the public-only models produced them.

## Reading

- The round-by-round gain replicates without the corpus and without any pre-labelling model (Johor +0.079, Labis +0.013).
- 320 Pahang images alone beat v0 (1,589 corpus images) at all three farms (v0's checkpoint was selected on validation; M1's was not).
- New farm vs more images of visited farms at equal size is mixed: S2 wins at Johor and Labis, S3 loses at Labis.
  Johor photographs carry about a third as many boxes per image (7.6 vs 20–22), so S3 removes far more labelled lesions than it adds.
