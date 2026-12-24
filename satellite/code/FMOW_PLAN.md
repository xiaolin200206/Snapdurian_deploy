# Places against pictures in satellite images: analysis plan

Commit this file, the scripts in this folder and the frozen design (`design_fmow/`) **before** running `train`. Image
features were extracted before this plan was written. No model had been trained on them and nothing had been scored.

## Question

On camera-trap images, images from a new place are worth more than images from a known place, and this advantage shrinks
as the archive covers more places. Does the same hold for a different kind of image, and does the rule taken from camera
traps hold there without any adjustment?

## What is already known, from camera traps only

One visit adds 12 images of an animal from one place, either new or already in the archive. The archive has 30 images of
the animal. Recall gained by going to a new place instead of returning (6 animals scored at every level):

| Places in the archive | 1 | 2 | 3 | 5 | 8 | 15 |
|---|---|---|---|---|---|---|
| New minus return | +0.095 | +0.078 | +0.064 | +0.036 | +0.034 | +0.010 |

The advantage falls along a straight line on the logarithm of the number of places: -0.022 per doubling, R2 0.98. Half of
it is gone at 4.5 places (95% interval over animals 3.8 to 5.7) and nothing is left at 20 (14 to 32). This calibration
(`iwildcam_places_curve.py`, design in commit e956f59) was not a test. It fixes the rule below.

**Rule**: go to new places until the archive covers about eight. By then two thirds of the first advantage is gone.

## Design (metadata only, no model output)

- **Data**: FMoW as released with WILDS 1.1, without the sequestered images: 470,086 satellite images of 107,422 objects
  in 62 land-use categories and 207 countries. Place = country. Burst = object (several images of one object).
- **Draws**: eight. In each, countries are divided by hash into archive (about 40%), visit (20%) and target countries
  (40%), and half of the categories are made scarce. The partitions are those of 400 hashed ones with the most scorable
  categories.
- **Archive**: 12,000 images. A scarce category has 30 images (15 objects, two images each) from p countries, for
  p = 1, 2, 3, 5, 8 and 15. The other categories fill the archive and are the same in every arm.
- **One visit** adds 12 images (6 objects) of every scarce category from one country: a **new** one, or one that the
  archive has for this category (**return**). The new images are the same for every p. Four repetitions.
- **Targets**: target countries with at least 10 objects of the category (one image each, at most 60). A target country
  is in no archive, visit or validation set of its draw.
- **Models**: linear heads on frozen features with the recipe of the camera experiments, seeds 0, 1 and 2. Features: the
  same ImageNet ResNet-50, at the 224-pixel size of these images.
- **Outcome**: recall of the category at the target. Advantage A(p) = new minus return.
- 60 categories are scored, 55 of them at both 3 and 15 countries, in 112 target countries.

## Primary tests

- **F1**: A(3) is above zero.
- **F2**: A(3) - A(15) is above zero.
- **F3, the camera rule**: at 3 places more than a third of the first advantage is left, and at 15 less than a third:
  A(3) - A(1)/3 > 0 and A(1)/3 - A(15) > 0. Both parts are needed. On camera traps they were +0.032 and +0.022. The rule
  uses shares because the size of recall gains differs between kinds of image.

Each category counts once, over the categories scored at every level that a test uses. With three tests, 98.3% intervals
are used: Student's *t* over categories, and a bootstrap over target countries (5,000 replicates, seed 0). A test is
confirmed if both intervals lie above zero, refuted if both lie below zero (F3: if either part does), and otherwise not
confirmed. If F1 is confirmed below 0.01 it is reported as too small to matter.

## Secondary analyses

- The curve at all six levels, and the straight line on log2(p). Expected from camera traps: half of the advantage gone
  between 2.5 and 8 countries, nothing left between 10 and 40. This is reported as met or not met, without a test.
- Everything again with features of a ViT-B/16 (IMAGENET1K_SWAG_LINEAR_V1). A finding is called robust to the image model
  if its test is confirmed with both.

## Limits known in advance

- A country is much larger and more varied than a camera site, so "place" does not mean the same thing.
- At a fixed number of images, more places means fewer objects per place. The archive has 15 objects per category, so at
  p = 15 a known country has shown only one. The number of places at which the advantage ends may therefore depend on the
  size of the archive. The rule is tested for 30 images per category only.
- In invented data in which every category looks a little different in every country, and nothing else is special, the
  curve had a similar shape and F1 to F3 were confirmed. In invented data without such differences F1 failed for camera
  traps. A confirmed F3 therefore supports this simple reason. It is not evidence for a special law.
- Recall is scored, not precision. Class counts are equal in the compared arms.

The test is run once. All results are reported whatever their direction.
