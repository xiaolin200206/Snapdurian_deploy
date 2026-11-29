# Registered models: provenance and in-distribution check (2026-11-29)

Produced by `notebooks/check_model_provenance.ipynb` on Google Drive. Exploratory record, not pre-registered.

## 1. Hashes, export metadata and run folders

| model | ONNX found | ONNX hash = registered | exported (UTC) | Ultralytics | run folder(s) | epochs in folder | folder best.pt = registered |
|---|---|---|---|---|---|---|---|
| S1_s0 | True | True | 2026-11-08T03:59 | 8.4.182 | S1_s0 | [150] | [True] |
| S1_s1 | True | True | 2026-11-08T04:38 | 8.4.182 | S1_s1 | [150] | [True] |
| S1_s2 | True | True | 2026-11-08T05:17 | 8.4.182 | S1_s2 | [150] | [True] |
| R0_s1 | True | True | 2026-11-08T05:56 | 8.4.182 | R0_s1 | [150] | [True] |
| R0_s2 | True | True | 2026-11-08T06:34 | 8.4.182 | R0_s2 | [150] | [True] |
| S2_s0 | True | True | 2026-11-08T07:20 | 8.4.182 | S2_s0 | [150] | [True] |
| S2_s1 | True | True | 2026-11-08T08:05 | 8.4.182 | S2_s1 | [None] | [None] |
| S2_s2 | True | True | 2026-11-08T09:06 | 8.4.182 | S2_s2 | [35] | [False] |
| R1_s1 | True | True | 2026-11-08T09:51 | 8.4.182 | R1_s1 | [150] | [True] |
| R1_s2 | True | True | 2026-11-08T10:36 | 8.4.182 | R1_s2 | [150] | [True] |
| S3_s0 | True | True | 2026-11-20T10:14 | 8.4.182 | S3_s0 | [150] | [True] |
| S3_s1 | True | True | 2026-11-20T11:02 | 8.4.182 | S3_s1 | [150] | [True] |
| S3_s2 | True | True | 2026-11-20T11:50 | 8.4.182 | S3_s2 | [150] | [True] |
| R2_s1 | True | True | 2026-11-20T12:37 | 8.4.182 | R2_s1 | [150] | [True] |
| R2_s2 | True | True | 2026-11-20T14:13 | 8.4.182 | R2_s2 | [115] | [False] |
| v0 | True | True | 2026-10-18T16:30 | 8.4.182 | unified_640_11cls_v5_seed0 | [150] | [None] |
| v1 | True | True | 2026-11-01T15:36 | 8.4.182 | v1 | [150] | [None] |
| v2 | True | True | 2026-11-07T17:05 | 8.4.182 | v2 | [150] | [None] |
| v3 | True | True | 2026-11-20T06:09 | 8.4.182 | v3 | [150] | [None] |

(None in the last column: no best.pt hash was registered for that model.)

## 2. merged_v5 val mAP50 of each registered ONNX (all classes, server pre-processing)

| step | deployed | re-run 1 | re-run 2 | swap s0 | swap s1 | swap s2 |
|---|---|---|---|---|---|---|
| step 1 | v0: 0.426 | R0_s1: 0.443 | R0_s2: 0.444 | S1_s0: 0.440 | S1_s1: 0.421 | S1_s2: 0.428 |
| step 2 | v1: 0.444 | R1_s1: 0.439 | R1_s2: 0.434 | S2_s0: 0.435 | S2_s1: 0.445 | S2_s2: 0.420 |
| step 3 | v2: 0.438 | R2_s1: 0.442 | R2_s2: 0.429 | S3_s0: 0.443 | S3_s1: 0.421 | S3_s2: 0.436 |

v3: 0.441.

## Conclusion

- All 19 scored ONNX files match their registered SHA-256 and were exported with Ultralytics 8.4.182.
- The Drive run folders of S2_s1 (missing), S2_s2 (35 epochs) and R2_s2 (115 epochs) do not hold the registered runs:
  their best.pt differs from the registered one. They were overwritten afterwards, most likely by an overlapping or
  restarted Colab session (see the S2_s0 note in `sequential/h3_models.md`).
- The registered S2_s1, S2_s2 and R2_s2 come from complete 150-epoch runs: (a) the queue exports an ONNX only after
  `model.train` returns, and patience is 150, so no early stop; (b) the gaps between consecutive exports, which equal
  the training time of the later job in a sequential queue, are 45, 61 and 96 min, against 38–48 min for verified
  complete runs and about 11 min for 35 epochs (R2_s2's 96 min fits an interrupted attempt plus a complete re-run);
  (c) on merged_v5 val they score 0.445, 0.420 and 0.429, inside the 0.420–0.445 range of the verified complete
  models (S1_s1 and S3_s1, both verified, score 0.421).
- In distribution the deployed models are not higher than their re-runs (v0 0.426 is the lowest of its step), in line
  with `deployed_vs_reruns.md`.
