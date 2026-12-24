# Satellite images with a larger archive: analysis plan

Commit this file, the script and the frozen design (`design_size/`) **before** running `run_size.sh`. The results of the
first satellite test (`results_fmow/`) are in the same commit, because they are the reason for this one.

## Why

The first satellite test (design in commit b5965f3) confirmed F1 and F2 with both image models: a new country is worth
more than a return visit when the archive has 3 countries, and this advantage is smaller with 15 countries. F3, the exact
rule taken from camera traps, was not confirmed. The advantage in F1 was small: +0.0095 with ResNet-50, below the 0.01 that
the plan had called large enough to matter, and +0.0114 with ViT.

Looking at the results afterwards suggested a reason. With 30 images of a category in an archive of 12,000, recall before
adding images was only 0.05 on average (ResNet-50, 3 countries), and below 0.02 in 41 of the 59 categories. Where a model recognises
almost nothing, no kind of image can show a difference. In the third of the categories with the highest recall the
advantage at 3 countries was +0.023 (ResNet-50) and +0.029 (ViT). This reason was found after the fact, so it is tested here.

## Design (metadata only, no model output)

As in the first satellite test, with these differences:

- Each scarce category has 15 or **45 objects (30 or 90 images)** in the archive, from the same p countries. The small
  archive is part of the large one. Both training sets have 12,000 images: the larger one replaces other images.
- p = 2, 3, 5, 8 and 15. Only categories that have every p at both sizes are used: 48 categories in 108 target countries.
- One visit adds the same 12 images (6 objects from one country, new or return) to both archives. Three repetitions.
- New random partitions of the countries, eight draws. ResNet-50 and ViT-B/16 features as before, seeds 0, 1 and 2.

The images come from the same data set as in the first test and the categories overlap. This test asks whether the finding
grows once the model can recognise the categories. It is not an independent repetition on new data.

## Primary tests, with 90 images per category

- **S1**: the advantage of a new country over a return visit at 3 countries is above zero. If it is confirmed, it is
  reported whether the mean is at least 0.01, the size already used in the first test.
- **S2**: the advantage at 3 countries minus that at 15 countries is above zero.

With two tests, 97.5% intervals are used: Student's *t* over categories, and a bootstrap over target countries (5,000
replicates, seed 0). A test is confirmed if both intervals lie above zero, refuted if both lie below zero, and otherwise
not confirmed. ResNet-50 is the primary model. A finding is called robust to the image model if ViT confirms it too.

## Secondary analyses (95% intervals, no test)

- The curve at all p for both sizes.
- **Does the number of places that is enough depend on the size of the archive?** The share of the advantage at 2 and 3
  countries that is left at 8 and at 15, for both sizes, and the difference between the sizes.
- The same for the categories that the model can recognise: mean recall before adding images, with 90 images, at least 0.10.

## Known in advance

- Trials with invented features (one seed, 20 epochs), 90 images per category. When categories look different in different
  countries, both tests were confirmed (+0.023 and +0.013), and the advantage was smaller with 30 images, where recall was
  low. When only the countries differ, in a way that all categories share, both were confirmed with small values (+0.006
  and +0.005). When nothing depends on the country, neither was confirmed (+0.0007 and +0.0020). A confirmed result
  therefore shows that countries differ in what their images show. It does not say in which way.
- Recall is scored, not precision. Class counts are equal in the compared arms.
- The camera rule of "about eight places" is not tested again. It failed as an exact rule in the first satellite test and
  will not be presented as one.

The test is run once. All results are reported whatever their direction.
