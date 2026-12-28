# Hospitals: a forecast for a field that the account has never seen

Commit this folder **before** running `run_hospitals.sh first`. When this plan was written, no feature of these images had been computed, no model had been
trained on them and nothing had been scored. The lists in `design/` were made from the names of the images alone.

## Why

The account (`../paper/`, `../locked/`): the score of a model at new places is S = a - B C - W / N, where C is the sum of the squared shares of the places in the
training data and N the number of records. A visit that supplies a share f of the enlarged data is therefore worth more at a new place than at a known place that
holds a share s of the archive by

    A = 2 f (1 - f) B s

It was found in camera traps, villages and satellite images of land use, where a place is a point or a country on the map. Here the places are hospitals and the
images show tumors under the microscope. Hospitals differ in how they cut, stain and scan tissue, and in their patients. That slides carry the signature of their
hospital is known (Howard et al., Nat. Commun. 12, 4423, 2021). What the next patient is worth, at a new hospital or at a known one, is not.

The account gets one thing from this field: archives before any visit. From these it has to forecast what every visit will bring.

## Order of events

1. This plan, the code and the lists are committed.
2. `run_hospitals.sh first`: the archives are trained and scored, B and W are computed from them, and `forecast.json` is written. No visit is trained.
3. `forecast.json` is committed to the public repository.
4. `run_hospitals.sh second`: the visits are trained and scored. The script refuses to start before the forecast is in the repository.

Nothing is left to choose after step 1. If something has to be changed, the change is committed as an amendment before the step that it concerns.

## Data

- **Images**: TCGA-UT (Komura et al., Cell Rep. 38, 110424, 2022), as published at https://huggingface.co/datasets/dakomura/tcga-ut (revision `f4efeeb`): 271,710 images of 256 x 256
  pixels at 0.5 micrometers from tumor regions of 8,736 slides of 7,175 patients in The Cancer Genome Atlas, 31 kinds of cancer. License CC BY-NC-SA 4.0. No image is in this repository.
- **Place = hospital.** The second field of a patient's barcode names the source of the tissue (`tissueSourceSite.tsv`, U.S. National Cancer Institute). A hospital has one code for each kind of
  cancer, and its name is written in several ways. `hospitals_sites.py` joins the names of one hospital; in doubt two names are joined, because a hospital that is called new must be new.
  Companies, tissue banks and study groups gather tissue from several hospitals and are left out. This leaves 5,897 patients of 112 hospitals.
- **Burst = patient.** Ten images of each patient are used, from as many of the marked tumor regions as possible.

## Design

- **Draws**: twelve. In each, the hospitals are divided by hash into three separate groups: for archives (half), for visits (15%) and as targets (35%). The divisions are those of 20,000 in
  which most cancers can be tested, preferring cancers that the draws chosen before have tested least.
- **Archive**: 12,000 images. Each tested cancer (14 to 16 in a draw, 18 in all) has 150 of them, from 15 patients. They come from 1, 2, 3, 5 or 8 hospitals (15; 8 + 7; 5 + 5 + 5; five times 3; seven times
  2 + 1). The sets are nested: every larger set of hospitals contains the smaller one, and the *home* hospital is in all of them. The other cancers fill the archive and are the same in every arm.
- **Two smaller archives** hold 9 patients of each tested cancer from 1 or 3 hospitals (9; 3 + 3 + 3), in the same shares as the archives of 15. They show what a patient is worth, and serve the forecast only.
- **One visit** adds 6 patients (60 images) of every tested cancer from one hospital: a **new** one, or six more from the **home** hospital. The patients of a visit are the same for every
  number of hospitals in the archive. As many images of the other cancers leave, the same ones in both arms. Three repetitions in each draw.
- **Targets**: hospitals of the third group with at least 5 patients of the cancer (at most 20 are used), 65 in all. A target hospital has supplied nothing to the models of its draw, for any cancer.
  A cancer is tested in a draw only if it can be shown at all five numbers of hospitals, so that all archives face the same images.
- **Models**: linear classifiers on frozen features with the recipe of the camera experiments (AdamW, learning rate 0.001, weight decay 0.0001, batches of 1024, cosine schedule, 100 epochs, the epoch with the
  lowest loss on 2,000 images of other patients, seeds 0, 1 and 2). Features: ResNet-50 (IMAGENET1K_V2) at 256 pixels, primary; ViT-B/16 (IMAGENET1K_SWAG_LINEAR_V1) at 224 pixels, second.
- **Outcome**: recall, the share of the images of a cancer that the model names correctly, at target hospitals. Each cancer counts once, with the mean over draws, repetitions and target hospitals.

## Forecast

From the archives alone, for each image model:

- **B** is minus the least-squares slope of the mean recall of the five archives of 15 patients on their concentration C (1, 0.502, 0.333, 0.2 and 0.129).
- **W** is the mean gain in recall from 9 to 15 patients at equal C (1 and 3 hospitals), divided by 1/9 - 1/15.

With f = 6/21, and s the share of the home hospital in the archive (1, 0.533, 0.333, 0.2 and 0.133), the account then gives for all five archives

- the gain from a new hospital, B (C - (1 - f)^2 C - f^2) + W (1/15 - 1/21),
- the gain from the home hospital, which is smaller by 2 f (1 - f) B s,
- and this difference, the advantage of the new hospital.

## Tests

With ResNet-50 (ViT-B/16 beside it; a result is called robust to the image model if both confirm it). Every forecast value stands in `forecast.json`.

- **H1.** Archive of one hospital: 6 patients of a new hospital raise recall more than 6 more of the known one.
- **H2.** That advantage is larger with an archive of 1 hospital than with one of 8.
- **H3. Hospitals or patients?** 15 patients of 8 hospitals against 21 patients of 1 hospital. The account forecasts which of the two is better: the difference is B (1 - 0.129) - W (1/15 - 1/21).

Three tests, so 98.3% intervals: Student's *t* over cancers, and a bootstrap over target hospitals (5,000 replicates, seed 0). H1 and H2 are confirmed if both intervals lie above zero, refuted if both lie
below zero, and otherwise not confirmed. H3 is confirmed if both intervals lie on the side of zero that was forecast, and refuted if both lie on the other side.

The account can also forecast that hospitals hardly matter. If the forecast for H1 is below 0.01, an advantage below 0.01 is what it predicts, and the result is reported in these words.

**The size** is reported without a criterion: R2 of the five forecast advantages and of the ten forecast gains against the line of equality, and the least-squares slopes through the origin, for each image model
and for both. In the earlier test with unequal shares the account ranked the visits well and promised half as much again as they brought (`../locked/`, V3).

## Known in advance

- Trials with invented features and the real lists (`simulate_hospitals.py`, `simulation.csv`; three trials in each world). They were run before the two smaller archives were added, so that they show no forecast of
  H3; archives, visits and targets are the same. In the first world hospitals do not differ, in the others they differ by a little and by more:

| Differences between hospitals | B | H1: forecast | measured | H2: forecast | measured | H3: measured |
|---|---|---|---|---|---|---|
| none | 0.001 to 0.003 | 0.000 to 0.001 | -0.001 to 0.001 | 0.000 to 0.001 | -0.001 to 0.001 | -0.044 to -0.043 |
| small | 0.023 to 0.031 | 0.010 to 0.013 | 0.011 to 0.013 | 0.008 to 0.011 | 0.008 to 0.012 | -0.016 to -0.009 |
| larger | 0.044 to 0.065 | 0.018 to 0.026 | 0.021 to 0.026 | 0.016 to 0.023 | 0.017 to 0.022 | 0.016 to 0.037 |

  H1 and H2 were confirmed in all six trials with differences and in none of the three without. H3 can come out on either side, which is why its forecast needs W. With the final code one more run with
  invented features went from the first step to the last. No real image was used.
- A hospital differs from another in its patients as well as in its slides. The test does not separate the two.
- The tested cancers are the frequent ones. The other cancers have more images in the archive than they do.
- The draws share hospitals. The intervals therefore treat cancers and target hospitals as units, not draws.
- The image models were made for everyday photographs. No model made for pathology is used, because several of those were trained on the slides of this very collection.
- Recall is scored, not precision. The numbers of images of each cancer are equal in the arms that are compared.
- This is a test of an idea about training data. It is not a diagnostic tool.

Each step is run once. If the machine stops, the run is continued, and finished parts are not run again. All results are reported whatever their direction.
