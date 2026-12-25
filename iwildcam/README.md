# Camera traps (WILDS-iWildCam v2.0)

This folder holds one retrospective analysis and the registered tests that followed it. Each registered test has a frozen design and a
plan that were committed before its models were trained.

| Analysis | Design | Plan | Script | Results |
|---|---|---|---|---|
| Two chains of locations (retrospective, not registered) | `design/` | this file | `iwildcam_replication.py`, `iwildcam_controls.py` | `results/` |
| 870 pairs of locations | `design_pairs/` | `SITEPAIRS_ANALYSIS_PLAN.md` | `iwildcam_sitepairs.py` | `results_pairs/` |
| Same animals from known places | `design_species/` | `SPECIES_CONTROL_PLAN.md` | `iwildcam_species_control.py` | `results_species/` |
| Untouched locations | `design_ood/` | `OOD_VALIDATION_PLAN.md` | `iwildcam_ood_validation.py` | `results_ood/` |
| Narrow and wide archives | `design_places/` | `PLACES_TEST_PLAN.md` | `iwildcam_places_test.py` | `results_places/` |
| Curve over 1 to 15 places (calibration) | `design_curve/` | `OVERNIGHT_PLAN.md` | `iwildcam_places_curve.py` | `results_curve/` |
| Second image model and false alarms | `design_overnight/` | `OVERNIGHT_PLAN.md` | `iwildcam_overnight.py` | `results_overnight/` |

The two chains and the 870 pairs belong to study 1 of the [front page](../README.md), the other analyses to study 2. The rest of this file describes the two
analyses of study 1.

## Question

At a fixed training-set size, is it better to replace 200 corpus images with 200 images from a camera
location the model has not seen? The comparison is scored on held-out camera sequences of the *next*
location in a chain. This mirrors H3 of the durian study.

## Design (`design/`)

- Data: WILDS-iWildCam v2.0, locations of the in-distribution splits only (`train`, `id_val`, `id_test`).
  The official out-of-distribution `val` and `test` locations are never used.
- Each location's camera sequences are split in half by a fixed hash. The *adaptation* half supplies the
  images a team would collect; the *evaluation* half is held out. No burst of frames spans both halves.
- Two disjoint chains of four locations are chosen by a deterministic search over metadata only; no model
  output enters the choice. The search maximizes the overlap between species frequent in one location's
  adaptation half and the next location's core species. **This favours the swap; see the control below.**
  - Chain 1: 26 → 54 → 63 → 221
  - Chain 2: 162 → 117 → 255 → 102
- Corpus: 12,000 training images and 2,000 validation images, drawn by hash from all other in-distribution
  locations, with at least 50 corpus images of every target core species.
- At step k of chain c, the baseline trains on the corpus plus the adaptation images of the chain's earlier
  locations. The swap removes 200 corpus images (hash of c, k) and adds the 200 adaptation images of location k.
  Both are scored on the evaluation half of location k+1.
- Metric: macro recall over the target location's core species.
- `design.json` SHA-256: `c2992ac4c19519feb57c9d4cb8e82b49a651c3465222f62c89e52f7d141398cb`.
  `universe.csv` lists every image used and its role.

## Models

- Linear heads on frozen ImageNet ResNet-50 features (torchvision `IMAGENET1K_V2`, 448 px), AdamW,
  learning rate 1e-3, weight decay 1e-4, cosine schedule, best epoch by corpus-validation loss, seeds 0–2.
- End-to-end fine-tuning of the same network at the first step of each chain (learning rate 1e-4,
  6 epochs, batch 32, seeds 0–2).

### Training length: why the reported linear heads use 100 epochs

The first linear run (`results/linear_*`, `run_pipeline.sh`) used 30 epochs with batch 1024. Every head then
selected its last epoch, and the corpus-validation loss (about 1.01) was far above what longer training
reaches (about 0.60). All linear heads were therefore retrained for 100 epochs (`run_converged.sh`).

The paper reports the 100-epoch, batch-1024 run. Halving the batch, which doubles the number of updates,
changes the mean swap effect by less than 0.001, so these heads have converged. Under a cosine schedule the
best epoch falls near the end because the learning rate reaches zero there; that alone does not show a
lack of convergence. The 30-epoch results are kept as a sensitivity analysis.

## Control: is the gain an artefact of species-matched chains?

Each transition is repeated with the 200 adaptation images of each of the four locations of the *other*
chain in place of the preceding location. The removal set, seeds and training are the same, and only linear
heads are trained. The baseline, main-design and control heads are all trained in the same run
(`iwildcam_controls.py`). The control was added after the main results were known.

## Results (paper numbers)

Run `python code/summarize_controls.py` to recompute these numbers. It writes `results/controls_pooled_summary.csv`.

| Setting | Swap | Positive transitions | Positive pairs | Mean | 95% interval |
|---|---|---|---|---|---|
| 100 ep, batch 1024 (main text) | preceding location | 5/6 | | +0.017 | +0.006 to +0.028 |
| 100 ep, batch 1024 (main text) | other-chain locations | 5/6 | 18/24 | +0.011 | +0.004 to +0.019 |
| 100 ep, batch 512 | preceding location | 5/6 | | +0.017 | +0.006 to +0.028 |
| 100 ep, batch 512 | other-chain locations | 5/6 | 19/24 | +0.011 | +0.003 to +0.018 |
| 30 ep, batch 512 | preceding location | 5/6 | | +0.014 | +0.003 to +0.025 |
| 30 ep, batch 512 | other-chain locations | 6/6 | 20/24 | +0.011 | +0.004 to +0.018 |
| 30 ep, batch 1024 (first run) | preceding location | 6/6 | | +0.015 | +0.006 to +0.024 |
| Fine-tuned (first step of each chain) | preceding location | 2/2 | | +0.025 | +0.014 to +0.039 |

The Pearson correlation between species overlap and the effect, over all 30 swaps, is 0.22, 0.30 and 0.15
across the three control settings.

**Intervals.** Per-transition intervals come from a sequence bootstrap within the target location
(2,000 replicates), with baseline and swap predictions kept paired. The interval for the mean over
transitions combines the per-transition standard errors; transitions are independent because their targets
differ. For the other-chain mean, the four locations at a transition share a target and are treated as
perfectly correlated, which widens the interval. The first-run and fine-tuning intervals come from the
pipeline's own bootstrap over the saved predictions (`results/*_report.md`). The control script does not save
per-image predictions.

All intervals describe this set of locations. They are not estimates over all possible camera sites.

## Files

```
code/iwildcam_replication.py   prepare (design) · extract (features) · linear · finetune · summarize
code/iwildcam_controls.py      baseline + main design + other-chain controls, linear heads (--tag names outputs)
code/run_pipeline.sh           prepare → extract → linear (30 epochs) → summarize
code/run_finetune.sh           end-to-end fine-tuning, first step of each chain
code/run_controls.sh           controls, 30 epochs, batch 512 (the script's default batch)
code/run_converged.sh          controls, 100 epochs, batch 1024 and batch 512 (the reported run)
code/summarize_controls.py     recomputes the table above
code/README_CN.md              step-by-step run notes for a rented GPU instance (Chinese)
design/                        frozen design, image universe, location summary, design hash
results/linear_*, finetune_*   first run (30 epochs) and fine-tuning: results, predictions, reports
results/controls_*_<tag>.*     controls: per-seed results, per-transition summaries, reports
logs/                          run logs
figures/fig_iwc.py             paper Fig. 3 (python fig_iwc.py ../results ../design/design.json fig3)
```

`results/controls_results_e100_b1024.csv` holds the per-seed results of the reported run.

## Rerun

1. Download WILDS-iWildCam v2.0 (labelled bundle only).
2. Set `TASK_ROOT` to a directory with `data/iwildcam_v2.0/` and copy `design/` into it. With `design.json`
   present, `prepare` keeps the frozen design and does not regenerate it.
3. Run `run_pipeline.sh`, then `run_finetune.sh`, then `run_converged.sh`.

One GPU is enough. Feature extraction is the slow step. The linear heads take minutes.

## Site-pair analysis (pre-registered)

The site swap applied to every ordered pair of the 30 largest eligible in-distribution locations (870 pairs).
The design (`design_pairs/`, SHA-256 `35236819993a0eccb5ab8f4bd855e3bfeb8b470911ecd04fcbb4e63115ea1326`),
the analysis plan (`code/SITEPAIRS_ANALYSIS_PLAN.md`) and the script (`code/iwildcam_sitepairs.py`) were committed in
`197a218` (13 December 2026, 11:32 UTC+8) before any model of this analysis was trained.

- Corpus: 12,000 training and 2,000 validation images from in-distribution locations outside the pool.
- Baseline: the corpus. Swap(s): corpus minus 200 images (hash of s) plus 200 adaptation images of s.
- 93 linear heads (baseline + 30 swaps, seeds 0–2), scored on the evaluation half of every other pool location.
- Primary metric: macro recall over the target's core species with at least 50 corpus images.

Run: `bash code/run_sitepairs.sh prepare`, commit `design_pairs/`, then `bash code/run_sitepairs.sh run`.

Results (`results_pairs/pairs_report.md`, primary metric):

- Mean effect over 870 pairs: +0.0118 (95% two-way cluster bootstrap +0.0063 to +0.0181); 23 of 30 targets gain on average.
- Species overlap is the strongest predictor (Spearman 0.52; +0.0121 per SD with target fixed effects, +0.0081 to +0.0174).
- Choosing the source with the highest species overlap: +0.0342 (+0.0226 to +0.0461), +0.0224 above a random new site.
- Choosing the most visually similar source (label-free): +0.0247 (+0.0089 to +0.0396).
- Choosing the source most different from the corpus: −0.0019 (−0.0035 to −0.0003).
- Best source in hindsight (upper bound): +0.0654.
