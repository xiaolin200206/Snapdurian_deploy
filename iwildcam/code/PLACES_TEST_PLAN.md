# Few places against many places: analysis plan

Commit this file, `iwildcam_places_test.py` and the frozen design (`design_places/`) **before** running `train`.

## Question

Images from a new location help some animals and not others. Is that because the archive shows the first kind at only a
few places? If so, the archive's own records tell when a new site is worth a visit.

## What is already known

- One-time validation (commit 67be04c): for the main animal group, images from a new location gained 0.0210 more
  recall than old images of the same species (97.5% interval 0.0090 to 0.0339). For the other groups neither kind of
  image helped. The rule that chooses a location from five named photographs was not confirmed (+0.0072, 97.5% interval
  -0.0007 to 0.0152).
- Exploration of those predictions and of the earlier ones, by animal. Only pairs whose source supplies at least ten
  images of the animal are used.

  | Places of the animal in the archive | Earlier 30 targets: new / old images | Later 32 targets: new / old images |
  |---|---|---|
  | 2 to 5 (12 animals in each set) | +0.131 / +0.046 | +0.115 / +0.041 |
  | 6 to 15 (4 and 8 animals) | +0.083 / +0.107 | +0.054 / +0.066 |
  | 16 or more (3 and 5 animals) | -0.022 / -0.006 | -0.005 / +0.008 |

  The gain falls with the number of places (rank correlation -0.73 and -0.77 over animals with at least five pairs).
  This was seen after the results were known. Both sets share one archive and most animals. The animals with few places
  are also harder, have fewer images and belong mostly to one group. Exploration cannot separate these reasons.

## Design (metadata only, no model output)

- **Test animals**: animals with at least 14 places among the in-distribution locations outside the pair pool, six of
  them with seven or more bursts of two or more images: classes 24, 32, 36, 48, 49, 52, 115 and 116. The full archive
  shows them at many places already.
- **Split**: those locations are divided into two halves by hash. One half supplies the archive and the other the
  targets, and then the halves change roles. Four splits give eight draws. The splits are the four of 400 hashed ones
  with the most testable animals. In a draw an animal is tested if the archive half has at least 3 places with seven
  bursts and 7 places in all, and the other half has at least 2 targets.
- **Archives**: 12,000 images each. Every test animal has 30 images, two from each of 15 bursts. In the **narrow**
  archive the bursts come from 3 places, five from each. In the **wide** archive they come from as many places as
  possible, those 3 included (7 to 15 places). An animal is left out of a draw if more than half of its wide-archive
  bursts would still come from those 3 places. All other images are the same in both archives.
- **Added images**: 12 images from 6 bursts per test animal, either from one **new place** outside the archive half or
  from the **same places**, two more bursts from each of the 3 places. Both archives receive exactly the same added
  images, and the same common images leave, so the size stays 12,000. This is repeated six times per draw.
- **Targets**: locations of the other half with at least 20 images of the animal in at least 3 bursts (up to 200
  images). A location that supplies new images in a repetition is not scored in it. No location of this half is in the
  archive or in the validation images of that draw. These locations supplied training images in earlier experiments of
  this project but have never been scored.
- **Models**: linear heads on the frozen ResNet-50 features, with the recipe and seeds 0, 1 and 2 as before.
- **Outcome**: recall of the test animal at the target.

The pool locations and the locations of the one-time validation supply some of the new images. They are not scored.

The first draft of this design, never committed, took one image from each burst and needed 12 to 15 bursts per place.
Only four animals qualified. It was changed after the counts of places and bursts were known and before any training.

## Primary tests

- **H3a**: with the narrow archive, images from a new place gain more than images from the same places.
- **H3b**: this advantage is larger with the narrow archive than with the wide one.

Each animal counts once: its value is the mean over draws, repetitions and targets. Two 97.5% intervals are computed,
Student's *t* over animals and a bootstrap over target locations (5,000 replicates, seed 0). A test is confirmed if
both intervals lie above zero, refuted if both lie below zero, and otherwise not confirmed. A confirmed advantage below
0.01 (one percentage point of recall) is reported as too small to matter, and no rule is drawn from it.

## Reading

- Both confirmed: at equal image counts, few places in the archive are a cause of the new-site advantage.
- H3a only: a new place helps the narrow archive, but it is not shown that the number of places is the reason.
- H3b only: the number of places matters for the comparison, but a new place is not shown to be the better choice.
- Neither: the pattern across animals has another cause, and the archive's place count is not offered as a rule.

## Secondary analyses (95% intervals)

The gain from each kind of image in each archive, the gain from the same new images in the narrow minus the wide archive,
the recall of the two archives before anything is added, all results by animal, and the primary estimates with each
animal left out in turn.

## Limits known in advance

- The test animals are common ones, mostly from the smaller animal groups. The scarce animals of the main group cannot
  be tested this way because no archive shows them at many places.
- For classes 115 and 116 the wide archive has only 7 to 10 places, so their contrast is weaker.
- At a fixed number of images, more places means fewer images per place. The test cannot separate the two.
- Recall is scored, not precision. The class counts are equal in the compared cases.
- Frozen ImageNet features with linear heads are used, as in the other experiments.

The test is run once. All results are reported whatever their direction.
