# Village wealth from satellite images: analysis plan

Commit this file, the script and the frozen design (`design_poverty/`) **before** running `run_poverty.sh`. When this plan
was written no image of this data set had been processed, no model had been trained on it and nothing had been scored. The
script that made the design reads country, year and position of the villages, not their wealth. The second satellite test
(`SIZE_PLAN.md`) was running and its results were not known.

## Question

In camera traps and satellite photographs, a visit to a new place was worth more than a return visit, and less so the more
places the archive held. Both data sets ask what is in the picture. A new place could then help only because it shows more
examples of some class. Here the answer is a number, the wealth of a village, and there are no classes. Is a survey in a
new country still worth more than a larger survey in a country already covered, and does that fade as countries are added?

## Data

PovertyMap as released with WILDS (Yeh et al. 2020): 19,669 villages in 23 African countries, each with one Landsat image
(224 x 224 pixels, 30 m) and an asset wealth index from household surveys. Place = country. Villages are identified in the
design by a hash, not by position. Villages without an image in the release are left out (at most 20, or the run stops).

## Design

- **Draws**: 6,000. In each, the 23 countries are put in random order: 12 for the archive, one for the new visit, 10 targets.
- **Archive**: 210 villages, spread evenly over the first p of the 12 countries, p = 1, 2, 3, 5, 8 and 12.
- **One visit** adds 84 villages (the same 40% as in the other two data sets) from one country: the **new** one, or one
  of the p countries in the archive, drawn at random (**return**; villages that the archive never uses). The new
  villages are the same for every p.
- **Models**: ridge regression on frozen image features, with the penalty chosen by leave-one-out error on the training
  villages. Features: the same ImageNet ResNet-50 as before (primary) and ViT-B/16, on the red, green and blue bands as
  standardised in the release and cut at 3 standard deviations. The infrared and night-light bands are not used.
- **Differences within countries**: before a model is fitted, the average image features and the average wealth of each
  training country are subtracted. The question for a target country is which villages are richer than others, and the
  models are trained on the same question. The same models trained on wealth as published are reported beside them.
- **Outcome**: Pearson correlation r between predicted and measured wealth over all villages of a target country.
  Advantage A(p) = r with the new country minus r with the return visit.

## Primary tests

- **P1**: A(1) is above zero.
- **P2**: A(1) - A(12) is above zero.

Each target country counts once. With two tests, 97.5% intervals are used, both with Student's *t* on 22 degrees of freedom:
one over the 23 target countries, and one from a jackknife that leaves out a country in all its roles at once (archive,
visit and target). A test is confirmed if both intervals lie above zero, refuted if both lie below zero, and otherwise
not confirmed. If P1 is confirmed it is reported whether the mean is at least 0.01, the size used in the satellite tests.
ResNet-50 is the primary model. A finding is called robust to the image model if ViT confirms it too.

The other data sets were tested at three places. Here one relation has to be learned instead of one per class, and in
trials with invented data most of the advantage was gone at three countries, so the tests start at one. The contrast of 3
with 12 countries is reported.

## Secondary analyses (no test)

- The curve at every p, and a straight line on log2(p).
- Everything with wealth as published, including urban and rural villages apart and the size of the errors (RMSE).
- Which new country: whether its likeness to the target, from unlabelled images alone, goes with its gain.

## Known in advance

Trials with invented images and invented wealth (600 draws):

| Invented world | A(1), within countries | P1 / P2 | A(1), as published |
|---|---|---|---|
| Wealth looks partly different in each country | +0.031 | confirmed / confirmed | +0.015 |
| Wealth looks the same everywhere; countries differ in average wealth and in overall look | +0.0007 | not confirmed / not confirmed | -0.015 |

In the second world a new country does harm when wealth is used as published, because the model learns to tell countries
apart. This is why the primary models learn differences within countries. It also means that the comparison with wealth as
published can come out below zero, and it will be reported if it does.

- 23 countries are few. The images come from another satellite than in the first satellite tests and are much coarser
  (30 m per pixel), but it is again a country-level comparison.
- The test is run once. All results are reported whatever their direction. No further data set is planned after it.

## Amendment 1 (25 December 2026, before any feature was saved, any model trained or anything scored)

The first run stopped by itself while it matched images to villages: 2,127 of the 19,669 villages of the design had no
image, above the limit of 20. The release stores latitude and longitude in single precision, so the fifth decimal used in
the hash differs by one in 2,126 cases, and one village is missing from the release. The script now also
accepts the keys of positions up to 0.000004 degrees (half a meter) away. Two images may not match the same village. The
design files, the tests and the analysis are unchanged. The cause was found from positions and years alone, without
using wealth. The results of the satellite test with a larger archive (`results_size/`) are in the same commit.
