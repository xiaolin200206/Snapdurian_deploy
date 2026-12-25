# Predictions fixed before the experiment: analysis plan

Commit this folder **before** running `run_locked.sh`. `predictions.csv` holds every predicted value. When this plan was written, none of the
models below had been trained and nothing had been scored.

## Why

The earlier tests showed that a new place is worth more than a return visit when the archive covers few places, and that the advantage fades as
places are added. An account from survey sampling was then found to describe those results. It was made after them. Here it has to predict results
that do not exist yet.

The account: the score of a model at new places is S = a - B C - W / N. N is the number of records and C is the sum of the squared shares of the places.
A visit that supplies a share f of the enlarged data is worth more at a new place than at a known place that holds a share s of the archive by

    A = 2 f (1 - f) B s

In the earlier tests every place of an archive had the same share, 1/p, so that the number of places and their shares could not be told apart. Here
they are set against each other. If only the number of places counted, it would not matter to which place of an archive one returns, and an archive
of five countries would beat one of two.

B, a and W are taken from the results in this repository (`poverty/results_poverty/`, `iwildcam/results_curve/`, `iwildcam/results_overnight/`) by `lock.py` and are not
fitted again. They stand in `parameters.json`.

## Part 1. Villages (`villages_shares.py`, design in `villages/`)

PovertyMap; features, regression and outcome as in the first village test (`poverty/code/POVERTY_PLAN.md`; models of differences within countries).

- **Draws**: 6,000 new ones. In each the 23 countries are put in random order: 5 for the archive, one for the new visit, 17 targets.
- **Archives** of 210 villages: 105+105, 168+42, 70+70+70, 126+63+21, 168+21+21, 42x5, 126+21x4 and 170+10x4.
- **One visit** adds 84 villages from a new country or from one country of the archive: the one with the largest share, the one with the smallest, and
  for 126+63+21 also the middle one. For 105+105 and 126+63+21 also visits of 42 and 168 villages. Villages of a return visit are never in the archive.
- 40 training sets for each draw and image model, and 20 advantages of a new country over a return visit.

Tests, with ResNet-50 (ViT-B/16 is reported beside it, and a result is called robust to the image model if ViT confirms it too):

- **V1. The share decides what a return is worth.** Archive 126+63+21: 84 more villages from the country with 21 raise the correlation more than 84
  more from the country with 126. Predicted difference 0.024 (ViT 0.015). If only the number of countries counted it would be zero.
- **V2. Shares beat number.** An archive of three countries in equal parts (70+70+70) beats an archive of five countries of which one holds 81%
  (170+10+10+10+10). Predicted difference 0.039 (ViT 0.024). If only the number of countries counted, five would win. Two countries in equal parts
  (105+105) are predicted to beat the five as well, by 0.019 (ViT 0.012); this is reported without a test.
- **V3. The size of the advantages.** The 20 predicted advantages explain at least half of the variance of the measured ones (R2 against the line of
  equality at least 0.5), and the least-squares slope of measured on predicted values, through the origin, lies between 0.67 and 1.5.

**The same money.** Published costs are US$540,000 of technical assistance for each national survey and US$323 for each household interview in Africa (Kilic, Serajuddin,
Uematsu and Yoshida, World Bank Policy Research Working Paper 7951, 2017, tables 1 to 3), with 25 households in a village. A survey of 700 villages in one country
then costs US$6.19 million. The same money pays for 316 villages in each of 2 countries, 188 in 3, 86 in 5, 28 in 8, or 9 in 10. These six archives are
compared in 3,000 further draws (`villages/draws_budget.csv`; the first country has at least 700 villages, the second at least 316; 13 targets).

- **V4.** 5 countries with 86 villages beat 1 country with 700. Predicted difference 0.076 (ViT 0.052).
- **V5.** 5 countries with 86 villages beat 10 countries with 9. Predicted difference 0.132 (ViT 0.065).

The scores behind V4 and V5 are predicted by the line S = a - B C - W / N fitted to the first test, which had 210 and 294 villages. They are extrapolations to 90 to 700
villages, and the line cannot hold for very small archives. The tests concern the order; the predicted scores are reported beside the measured ones.

V1, V2, V4 and V5 use two 98.75% intervals, because they are four: Student's *t* over the target countries (22 degrees of freedom), and a jackknife that leaves out
one country at a time in all its roles. A test is confirmed if both intervals lie above zero, refuted if both lie below zero, and otherwise not
confirmed. V3 is a condition on the two numbers; the jackknife interval of the slope is given beside it.

## Part 2. Camera traps (`cameras_shares.py`, design in `cameras/`)

iWildCam. Draws, halves, targets, validation images, other images, features and classifiers are those of the narrow and wide archives
(`iwildcam/code/PLACES_TEST_PLAN.md`), with both image models.

- **Archive**: 30 images of each animal (15 bursts, two images each) from three places with 9, 4 and 2 bursts. A second archive takes 5 bursts from each of the
  same places.
- **One visit** adds 6 bursts (12 images) of each animal to the first archive: from a new place, from the place with 9 bursts, or from the place with 2.
  Six repetitions in each of eight draws. An animal is scored in a draw if the places have enough bursts (4 to 8 of the 8 draws).

Test, with ResNet-50 (ViT-B/16 beside it):

- **C1. The share decides what a return is worth.** 6 more bursts from the place with 2 raise recall more than 6 more from the place with 9.
  Predicted difference 0.059 (ViT 0.051).

97.5% intervals over animals (Student's *t*) and over target locations (bootstrap, 5,000 replicates); confirmed if both lie above zero. The other predictions
(new place against each return, equal against unequal archive) are reported without a test.

The target locations have been scored before, in the tests from which B comes. The archives, their places and images are drawn anew.

## Part 3. The whole network (`cameras_network.py`, design of `iwildcam/design_places/`)

So far the models were linear classifiers on frozen features. Here all weights of the ResNet-50 are trained, for each of the 208 training sets of the
registered test of the narrow and wide archives. Lists, targets and tests are unchanged.

- Images of 256 x 256 pixels, random crops of 224 and random flips in training, whole images in scoring. From the ImageNet weights (IMAGENET1K_V2) with a new
  last layer: AdamW, learning rate 0.0002 falling to zero on a cosine, weight decay 0.0001, batches of 64, 8 epochs, one seed. The epoch with the lowest loss
  on the validation images is kept. No other setting will be tried.
- **W1** (as H3a): with the archive of 3 places, images from a new place raise recall more than images from the three known places.
- **W2** (as H3b): that advantage is larger with 3 places than with 7 to 15.

97.5% intervals over animals and over target locations; confirmed if both lie above zero. The account is applied by a fixed rule: B is the difference between
the recall of the wide and the narrow archive, divided by the difference of their concentrations, and the predicted advantage is B times 0.0816 with the narrow
archive and B times -0.0182 with the wide one (`parameters.json`, from the lists of images).

## Known in advance

Trials with invented data and the real designs, made before this plan was committed:

- Villages (`simulate_shares.py`, `simulation_shares.csv`): the first 600 draws of the shares and the first 300 of the same money, in three invented worlds, with B, a and W
  taken from the first village test in the same world. Measured differences, with the predicted ones in parentheses:

| Differences between countries | V1 | V2 | V4 | V5 | V3: R2, slope | R2 if only the number counted |
|---|---|---|---|---|---|---|
| none (B = -0.007) | 0.000 (-0.002) | 0.001 (-0.003) | -0.034 (-0.031) | 0.177 (0.251) | no advantages to explain | - |
| strength 1 (B = 0.068, about that of the real villages with ViT) | 0.012 (0.014) | 0.019 (0.022) | 0.040 (0.031) | 0.155 (0.236) | 0.92, 1.08 | -0.04 |
| strength 1.5 (B = 0.137, a little above that with ResNet-50) | 0.022 (0.028) | 0.034 (0.045) | 0.109 (0.092) | 0.150 (0.224) | 0.88, 0.94 | 0.07 |

  With differences between countries all five tests came out as predicted, with both intervals above zero. Without them V1 and V2 were zero and V4 was
  negative, so that these three can fail. V5 was positive in every world: it follows from the number of villages, and only shows that the best number of
  countries for a given sum is not the largest one. Its size is overestimated, because the line gives too low a score to 90 villages.
- Camera traps: the code of part 2 was run on invented features with differences between places, and that of part 3 on a few tiny invented images. Both ran
  to the end. No real image was used.

The account is an approximation. In the invented villages, archives with one large and several small countries score somewhat above the line
that fits equal shares, so that V2 is expected to come out smaller than predicted.

- Countries and target locations are the same as in the earlier tests. The training sets are new.
- With whole networks the recall of the test animals may be low, because 30 of 12,000 images show each of them. It is reported.
- Each part is run once. If a machine stops, the run is continued, and no finished model is trained again. All results are reported whatever their
  direction, also if a part cannot be finished.
