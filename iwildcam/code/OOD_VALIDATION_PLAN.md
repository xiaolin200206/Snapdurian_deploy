# Validation on untouched camera locations: analysis plan

Commit this file, `iwildcam_ood_validation.py` and the frozen design (`design_ood/`) **before** running `train`.

## Why

The site-pair extension and the species control used the in-distribution locations of WILDS-iWildCam. Rules were
compared there after the results were known. The 80 locations that WILDS sets aside as out-of-distribution (splits
`val` and `test`) have not been used in any step of this project. They are used here once.

## What is already known

- Species control (commit 73a8e3c): over pairs that share an animal, images from a new location gained 0.0158 more
  recall than old images of the same species (95% interval 0.0055 to 0.0255), and 0.0191 (0.0054 to 0.0304) with only
  the sources that have few shared bursts.
- That difference came from the main animal group, the 21 of the 30 locations that are connected through shared
  animals: +0.0179 (0.0084 to 0.0275, 420 pairs). In the second group (six locations; five targets with at least two
  core animals, 22 pairs) neither new nor old images changed recall (+0.0001 and +0.0004).
- Exploratory simulation on the 30 earlier targets: naming the animals in five photographs of the target and choosing
  the source where they are frequent gained 0.016 more than a random source. Always choosing location 2, the best
  source in hindsight, gained 0.024 more than a random source.

## Design (metadata only, no model output)

- **Targets**: every `val` or `test` location with at least two covered core animals. A core animal has at least 20
  images in at least 3 bursts of the evaluation images, and at least 50 corpus images. If fewer than 20 locations
  qualify, the limit of 20 images is lowered to 10. This is decided from the metadata, before training.
- **Preview**: for each target, five bursts with an animal are chosen by hash and one photograph is taken from each.
  These bursts are not used for evaluation. Their species names stand for a person naming the animals.
- **Evaluation**: the other bursts, in hash order, up to 4,000 images.
- **Sources**: the 30 locations of the pair design.
- **Models**: the baseline and, for each source, `swap` (its 200 images), `new_site` and `old_same` (the two arms of
  the species control). Corpus, removal order, features, linear-head recipe and seeds 0, 1 and 2 are unchanged:
  91 recipes, 273 heads.
- Effect = three-seed mean macro recall over the target's covered core animals ("empty" excluded) minus the baseline.

## Primary tests

Two tests, each with a 97.5% interval, so that the chance of any false confirmation is at most about 5%.

- **H1**: mean of `new_site` minus `old_same` over pairs in which the source has a core animal of the target, for the
  12 targets of the main animal group (a previewed animal is frequent at a source of that group): locations 3, 27, 57,
  101, 120, 260, 270, 289, 301, 309, 311 and 320. Two-way cluster bootstrap over sources and targets, 2,000
  replicates, seed 0.
- **H2**: gain of the source chosen from the five named photographs minus the mean gain of all 30 sources. The score of
  a source is the share of the five photographs whose animal is frequent there; tied sources are averaged. Student's
  *t* interval over targets.

A test is confirmed if its interval lies above zero, refuted if it lies below zero, and otherwise not confirmed.

H1 was limited to the main group after `prepare` had listed the targets and before any training. The first draft of
this plan, never committed, tested it over all 32 targets. The reason is the group difference above: where neither
kind of image helps, there is no gain to divide. A confirmed H1 is a statement about that group only.

Simulations from the earlier data give H1 a chance of about 0.8 of being confirmed if the effect is as large as before
and about 0.25 if it is half as large, and give H2 a chance of about 0.9. "Not confirmed" is therefore not evidence
that an effect is absent.

If H2 is confirmed but the rule does not also beat a random source of the same animal group (95% interval, secondary),
the claim is limited to finding a location with the right animals. This comparison has a chance of only about 0.55.

## Secondary analyses (95% intervals)

Each arm against the baseline and H1 for the main group, the other groups and all targets; H1 for sources with at most
15% shared bursts and with each target left out in turn; the visual rule from the same five photographs; the rule with
all core animals known; always location 2; the best source in hindsight; the named-photograph rule against always
location 2 and against a random source of the same animal group; H2 by animal group and by split.

## Limits known in advance

- The targets are new but the 30 sources are not, so the result speaks for new targets.
- 20 of the 32 targets belong to other animal groups, which have few sources here (six, or a single one).
- H2 compares with a random source. It does not show that the rule beats a good fixed source; that comparison is
  secondary and the exploratory data suggest a tie or a loss.
- Image counts per species in the metadata decide eligibility, so targets with few animals are not represented.

The locations are scored once. All results are reported whatever their direction, and no second version of the test is
run on these locations.
