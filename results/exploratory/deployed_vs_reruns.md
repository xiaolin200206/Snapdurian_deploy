# Deployed models vs their re-runs: training records on Drive

- merged_v5.zip: last modified 2026-10-18 14:18
- johor_train_all.zip: last modified 2026-11-20 04:54
- labis_train_all.zip: last modified 2026-11-28 06:43
- pahang_train_all.zip: last modified 2026-11-01 13:44
- penang_train_all.zip: last modified 2026-11-07 16:03

## step 1 (scored at Penang)

| model | folder | Ultralytics | trained (ckpt date) | epochs run | best epoch | val mAP50 best | val mAP50 last | hours |
|---|---|---|---|---|---|---|---|---|
| v0 | runs/unified_640_11cls_v5_seed0 |  |  | 150 |  | 0.4290 | 0.4130 | 1.08 |
| R0_s1 | runs_seq/R0_s1 |  |  | 150 |  | 0.4369 | 0.4283 | 0.64 |
| R0_s2 | runs_seq/R0_s2 |  |  | 150 |  | 0.4235 | 0.3994 | 0.64 |
| S1_s0 | runs_seq/S1_s0 |  |  | 150 |  | 0.4328 | 0.3921 | 0.64 |
| S1_s1 | runs_seq/S1_s1 |  |  | 150 |  | 0.4193 | 0.4187 | 0.64 |
| S1_s2 | runs_seq/S1_s2 |  |  | 150 |  | 0.4255 | 0.4006 | 0.63 |

Training arguments that differ from v0 (ignoring data, model, name, project, resume, save_dir, seed):
- R0_s1: none
- R0_s2: none
- S1_s0: none
- S1_s1: none
- S1_s2: none

## step 2 (scored at Johor)

| model | folder | Ultralytics | trained (ckpt date) | epochs run | best epoch | val mAP50 best | val mAP50 last | hours |
|---|---|---|---|---|---|---|---|---|
| v1 | runs_seq/v1 |  |  | 150 |  | 0.4326 | 0.4060 | 1.49 |
| R1_s1 | runs_seq/R1_s1 |  |  | 150 |  | 0.4262 | 0.4083 | 0.73 |
| R1_s2 | runs_seq/R1_s2 |  |  | 150 |  | 0.4301 | 0.4069 | 0.74 |
| S2_s0 | runs_seq/S2_s0 |  |  | 150 |  | 0.4337 | 0.4194 | 0.74 |
| S2_s1 | not found under runs_seq/ or runs/ | | | | | | | |
| S2_s2 | runs_seq/S2_s2 |  |  | 35 |  | 0.4048 | 0.4048 | 0.17 |

Training arguments that differ from v1 (ignoring data, model, name, project, resume, save_dir, seed):
- R1_s1: none
- R1_s2: none
- S2_s0: none
- S2_s2: none

## step 3 (scored at Labis)

| model | folder | Ultralytics | trained (ckpt date) | epochs run | best epoch | val mAP50 best | val mAP50 last | hours |
|---|---|---|---|---|---|---|---|---|
| v2 | runs_seq/v2 |  |  | 150 |  | 0.4307 | 0.4081 | 0.77 |
| R2_s1 | runs_seq/R2_s1 |  |  | 150 |  | 0.4243 | 0.4047 | 0.79 |
| R2_s2 | runs_seq/R2_s2 |  |  | 115 |  | 0.4336 | 0.4200 | 0.60 |
| S3_s0 | runs_seq/S3_s0 |  |  | 150 |  | 0.4370 | 0.3973 | 0.78 |
| S3_s1 | runs_seq/S3_s1 |  |  | 150 |  | 0.4310 | 0.3961 | 0.78 |
| S3_s2 | runs_seq/S3_s2 |  |  | 150 |  | 0.4405 | 0.4104 | 0.78 |

Training arguments that differ from v2 (ignoring data, model, name, project, resume, save_dir, seed):
- R2_s1: none
- R2_s2: none
- S3_s0: none
- S3_s1: none
- S3_s2: none
