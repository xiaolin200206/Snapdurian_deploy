# Species-matched control: analysis plan

Commit this file, `iwildcam_species_control.py` and the frozen design (`design_species/`) **before** running
`train`. This control was planned after the results of the 870 site pairs were known; it is registered before any
of its own models is trained.

## Question

In the site-pair extension, a new location helped targets that share animals with it and did not help the others.
Does the new location help because it is new, or only because it supplies more images of the shared species? If
old locations can supply the same species just as well, a new visit is not needed for the gain.

## Design (metadata only, no model output)

- Same 30 locations, 12,000-image corpus, validation set, features, removal order and linear-head recipe as the
  frozen pair design. The official out-of-distribution locations are not used.
- For every source location *s*, three arms each add the same number of images and remove the same corpus images:
  - `new_site`: images of *s*;
  - `old_same`: images from corpus locations that are not in the corpus or validation set, with exactly the same
    number per class as `new_site`;
  - `old_random`: unused images from corpus locations, drawn by hash.
- Old images from a burst that already has an image in the corpus are near-duplicates. Both old arms use them only
  after all other images of the class are used up; the design file records how many were needed.
- A class with too few unused old images is cut to the available number in both `new_site` and `old_same`, so the
  two arms always have identical class counts. Sources with fewer than 100 matched images are trained and
  reported but left out of the primary analysis.
- Seeds 0, 1 and 2; 1 + 30 x 3 = 91 recipes, 273 linear heads.

## Outcome

Effect = three-seed mean macro recall of an arm minus the baseline, on the evaluation half of target *t*.

- **Primary metric**: covered core species of *t*, without class 0 ("empty"), which is not a species.
- **Secondary metric**: covered core classes as in the pair extension, "empty" included.

## Primary analysis

Mean of `new_site` minus `old_same` over ordered pairs that share at least one frequent animal between their
adaptation halves, with a 95% two-way cluster bootstrap interval (sources and targets, 2,000 replicates, seed 0).

Reading, fixed in advance:

1. Interval above zero: the new location adds something beyond its species.
2. Upper limit below half of the `new_site` gain: the gain comes mostly from the species supplied.
3. Anything else: unclear, and neither claim is made.

If the `new_site` gain itself is not above zero in this run, no reading is given.

## Secondary analyses

The same table for all pairs, for the secondary metric, and `old_same` minus `old_random` (does matching the
species help without a new site?).

## Known limit

`old_same` draws from many old locations and `new_site` from one, so `old_same` images are more varied. This
makes a win for `new_site` harder, not easier.

All results are reported whatever their direction.

## Added after `prepare`, before any training

`prepare` showed that some `old_same` images share a burst with a corpus image, because rare classes have few other
unused images. Such near-duplicates weaken `old_same` and so favour `new_site`, the opposite direction to the limit
above. Sensitivity analysis: the primary analysis is repeated with only the sources in which at most 15% of the
`old_same` images share a burst with the corpus (`n_burst_in_corpus` / `n_matched` in `design_species.json`). If the
primary reading is "new location adds something" and this interval does not stay above zero, the result is reported
as unclear.
