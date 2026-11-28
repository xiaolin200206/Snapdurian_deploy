# Deployed versions (append BEFORE visiting the site where a version is first deployed)

| Version | Deployed for site | ONNX file | SHA-256 | Committed (MYT) |
|---|---|---|---|---|
| v0 | 1 Pahang | durian_11cls_640_v5.onnx (server: durian_11cls_640_v5_20261018_420b4c52.onnx) | 420b4c520f98f301b2fbbef7c471372e4091ccdd28692d7f9afbf6dda3d51dce | with prelock |
| v1 | 2 Penang | durian_11cls_640_v1_20261101_50a84f91.onnx (server: durian_11cls_640_v1_20261101_50a84f91.onnx) | 50a84f911ed337bf0f6fb45c967ff681354b6f214c6d928105fb4859e3c2187a | 2026-11-01T23:54:18+08:00 |
| v2 | 3 Klang (D7) → 3 Johor (D13) | durian_11cls_640_v2_20261107_0802aeb0.onnx (server: durian_11cls_640_v2_20261107_0802aeb0.onnx) | 0802aeb09d246344571e813b99dad1b06289911009778da0bcd4d6691ebcdc10 | 2026-11-08T20:16:24+08:00 |
| v3 | 4 Malacca (provisional, D7) → 4 Labis (D15) | durian_11cls_640_v3_20261120_97986361.onnx (server: durian_11cls_640_v3_20261120_97986361.onnx) | 9798636121b6c4a95a77ed90dfbe8b7da06d8b88f8a28d7756639a2730fbb566 | 2026-11-20T22:24:48+08:00 |
| v4 | 5 Johor (provisional, D7) → app only, after the study (D16); not scored. Served model from v4 is v4_1280 (`shadow_models.md`, D17) | durian_11cls_640_v4_20261128_ce7d71db.onnx | ce7d71db22f131b3de91dd6f3031a46b2efaf15dbb5af25038bcb21efc78cca7 | 2026-11-28T23:12:15+08:00 |
| v5 | 6 revisit, exploratory (provisional, D7) → not trained: no revisit within this study (D16) | | | |

From v4 the served model is the 1280-input v4_1280, recorded in `shadow_models.md` (D17). Rows from v5 on are versions after the study; each records its input size in the file name.
