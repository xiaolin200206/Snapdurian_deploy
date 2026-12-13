# iWildCam site-pair extension: analysis plan

Commit this file, the script `iwildcam_sitepairs.py` and the frozen design (`design_pairs/`) **before**
running `train`. Every number in the paper that comes from this extension is computed exactly as written here.

## Question

The main replication tested the site swap on two chains chosen for species overlap (6 transitions). This
extension asks, over every ordered pair of eligible camera locations:

1. **How large is the new-site effect in general?** At a fixed training-set size of 12,000 images, replacing
   200 corpus images with 200 images from a new location *s* changes recall at another location *t* by how much?
2. **Which new location is worth visiting?** Which properties of the pair (*s*, *t*) predict the effect, and
   how well do simple site-selection rules do?

## Design (generated once by `prepare`, metadata only, no model output)

- WILDS-iWildCam v2.0, in-distribution splits only (`train`, `id_val`, `id_test`); official OOD splits unused.
- Each location's camera sequences are split in half by the same hash as the main design
  (`site-split-v1|location=<loc>`): adaptation half and evaluation half.
- **Pool**: locations meeting the main design's eligibility rules (adaptation and evaluation halves of at
  least 200 images, at least 10 sequences, at least two frequent species in each half), ordered by the main
  design's size rule, first `--max-pool` (default 30) kept.
- **Corpus**: 12,000 training and 2,000 validation images drawn by hash from all in-distribution locations
  *outside* the pool, split by camera sequence as in the main design, with at least 50 corpus images of every
  core species of every pool location where the corpus pool allows it. Core species with fewer than 50 corpus
  images are recorded as *uncovered*.
- **Adaptation sets**: 200 images per pool location, chosen by hash.
- **Recipes** (seeds 0, 1, 2; linear heads on the main design's frozen ResNet-50 features, 100 epochs,
  batch 1,024, learning rate 1e-3, best epoch by corpus-validation loss):
  - baseline: the 12,000-image corpus;
  - swap(*s*): the corpus minus 200 images removed by a hash of *s*, plus the 200 adaptation images of *s*.
- **Pairs**: every ordered pair (*s*, *t*) of distinct pool locations. With 30 locations: 870 pairs, scored on
  the evaluation half of *t*. Only 3 + 3 x 30 = 93 heads are trained, because the baseline does not depend on
  the pair and swap(*s*) does not depend on *t*.

## Outcome

Effect(*s*, *t*) = three-seed mean of target-core macro recall of swap(*s*) minus baseline on the evaluation
half of *t* (as in the main design).

- **Primary metric**: macro recall over the *covered* core species of *t* (core species with at least 50
  corpus images), so that the effect is not driven by species the corpus lacks.
- **Secondary metric**: macro recall over all core species of *t*.

## Pre-specified analyses

1. **General effect.** Mean effect over all ordered pairs, with a 95% interval from a two-way cluster
   bootstrap (resample targets and sources independently, 2,000 replicates, seed 0). Also: share of pairs with a
   positive effect, and share of targets whose mean effect over sources is positive.
2. **Predictors.** For every pair:
   - `overlap`: share of *t*'s core species that are frequent in *s*'s adaptation half;
   - `visual_similarity`: cosine similarity between the mean feature of *s*'s 200 adaptation images and the
     mean feature of *t*'s evaluation images (unlabelled; a team could compute it from images alone);
   - `novelty`: cosine distance between the mean feature of *s*'s adaptation images and the corpus mean;
   - `n_species_s`: number of frequent species in *s*'s adaptation half.
   Linear regression of the effect on the standardized predictors with target fixed effects; coefficients with
   95% intervals from the same two-way cluster bootstrap. Also Spearman correlation of each predictor with the
   effect.
3. **Site-selection rules.** For each target *t*, choose a source among the other pool locations by:
   random (the mean over sources), highest `overlap`, highest `visual_similarity`, highest `novelty`; plus the
   best source in hindsight (oracle, an upper bound only). Report the mean effect of each rule over targets,
   with a target-bootstrap 95% interval, and the paired difference of each rule from random.

## Reporting

All results are reported whatever their direction. If the general effect is small or not distinguishable from
zero, that is the result. The main-design chains and their control are unchanged and remain reported as before.
