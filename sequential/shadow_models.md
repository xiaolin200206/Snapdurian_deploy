# Shadow models (D6: exploratory 640 vs 1280)

Each shadow model is trained on exactly the deployed version's training set with the deployed version's recipe
(Ultralytics 8.4.182, YOLO11s from COCO-pretrained `yolo11s.pt`, 150 epochs, AdamW, lr0 0.001, seed 0, close_mosaic 10,
fixed merged_v5 validation split), changing only `imgsz` 640 -> 1280 and `batch` 16 -> 8. Shadow models are never
registered in `versions_log.md`, never deployed and never used for pre-labelling. They are scored with
`dl.py score --site <site> --extra <name>=<onnx> --pair <name>:<version>` on the same locked even-tree test set as
the version they shadow; results go to `results/<site>/scores.json` (`kind: extra`). See `deviations.md`, D6.

Hashes are recorded here before the site on which the shadow model is scored is visited.

| name | shadows | scored on | ONNX file | ONNX SHA-256 | best.pt SHA-256 | trained |
|---|---|---|---|---|---|---|
| v0_1280 | v0 | Pahang | durian_11cls_1280_v0_1280_20261102_76734ad1.onnx | 76734ad115a94d891ed7ec45cbda7eaa5731921dd2e8fdc4c540f204c0aaa8df | 91687ba9c199a8de1735adaa56726b9d4778b8fee98ad5992fcbbbe84328dcc9 | 2026-11-02, A100, 1.28 h |
| v1_1280 | v1 | Penang | durian_11cls_1280_v1_1280_20261102_3805d2c6.onnx | 3805d2c62e704bf97f753d7d31e440be7aadc7c315cd9dbc169384b2c251eb9d | dd0ca22b1eb6f93e2104424126c4904da8e38bf24cdfe9226adab0e2bc99228d | 2026-11-02, A100, 1.61 h |
| v2_1280 | v2 | Klang → Johor (D13) | durian_11cls_1280_v2_1280_20261108_716a0afd.onnx | 716a0afde1b37185ef44edd1b48f5ff047afad354b91e291dae0c580edbbdc6e | a52f711a60b2478e777edd53139a6deccd3ef00380a8c6e9c07ba3f0ffa8a6a5 | 2026-11-08, L4, 3.06 h |
| v3_1280 | v3 | Malacca → Labis (D15) | durian_11cls_1280_v3_1280_20261120_aeee95ba.onnx | aeee95ba1e745fe36ca22e0d0d2f7a6ca2feb558aaf7da1801082accb92b02b4 | 964577833adf8efb20a205fd787398966412b46e1428e596804b76f97d786eef | 2026-11-20, L4, 3.29 h |

Final results (evaluator version 2, D11–D12; all four sites re-scored with it, so the evaluator-1 numbers that stood here earlier are superseded): v0_1280 − v0 at Pahang +0.0444 [−0.0118, +0.0728]; v1_1280 − v1 at Penang +0.0208 [−0.2357, +0.0357]; v2_1280 − v2 at Johor −0.0552 [−0.1005, +0.0857]; v3_1280 − v3 at Labis −0.0331 [−0.0636, +0.0094] (95% tree-bootstrap CIs, `results/<site>/scores.json`). Mean of the four paired differences −0.0058, so the D6 accuracy condition (mean > 0 with the CI excluding 0) is not met and **640 stays for the product** (D16; pooled CI in `results/summary.md`, D6 section). The size split is exploratory; at Labis the smaller-lesion half was −0.0501 [−0.1172, +0.0356].

Note (D13, recorded before the visit): Klang was cancelled; v2_1280 is scored at Johor (site 3) instead, against v2 on the same even-numbered trees.

## After the study (D17)

v4 and v4_1280 were both trained on all trees of the four sites plus merged_v5 (2,378 images; D16). The 640-input v4 is in
`versions_log.md`; v4_1280 is listed here and, from v4 on, is **the model the app serves** (D17). Neither is scored on any
study site. The D6 result above is unchanged: the switch to 1280 is a product decision outside the D6 rule (D17).

| name | role | ONNX file | ONNX SHA-256 | best.pt SHA-256 | trained |
|---|---|---|---|---|---|
| v4_1280 | served product model from v4 (D17) | durian_11cls_1280_v4_1280_20261128_ba86523a.onnx | ba86523af3ad13e7ef8054ae732216343a8a1925e1dcc4d04c3f0319d49a7b8d | 46e66d3469716e8fab04c437641c90ec414d6ff8372cd9cb432b2b5e3b910b29 | 2026-11-28, 2,378 images; resumed from epoch 41 after a Colab GPU change (D16) |

Hashes recorded 2026-11-28T23:12:15+08:00.
