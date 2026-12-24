# Robustness checks of the camera results: plan

Commit this file, `iwildcam_overnight.py` and `design_overnight/` before `train` is run.

These are checks of results that are already known (places test, commit f33b640, results in 8e502c0). No new claim is tested.

1. **Another image model.** The places test is repeated with features of a ViT-B/16 (torchvision weights
   IMAGENET1K_SWAG_LINEAR_V1, trained on other images than the ResNet-50, 224 x 224 pixels). Image lists, targets, seeds,
   linear heads and the two tests H3a and H3b with their 97.5% intervals are unchanged. The result is called robust to the
   image model if both are confirmed again. The places curve is repeated in the same way, without a test.
2. **False alarms.** The scored outcome so far is recall. The places test is trained again with the ResNet-50 and also
   with the ViT-B/16, and both are scored on 5,000 other images per draw. They come from the held-out locations, drawn by
   hash with at most 150 per location. A false alarm is an image of something else that is called the animal. Locations
   that supply new images in a repetition are not scored in it. Reported by archive and by added images, each animal
   counting once: recall, false alarms per 1,000 other images, and F1 at the natural share of the animal among the images
   of the held-out locations. If images from a new place raise recall but not F1 over images from the same places, the
   recall advantage is reported together with that limit.

All results are reported whatever their direction.
