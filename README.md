# Snapdurian_deploy

Code, registered designs, predictions and results of two studies by Lin Ding Shan, each with its own manuscript.

**1. Prospective deployment on durian farms.** *Prospective deployment reveals the value of new-site data for agricultural and ecological vision models.* A leaf-disease
detector is followed through four farms in a loop of deploying, collecting and retraining, and 870 pairs of camera locations show which location to add.

**2. The value of new data.** *The value of new data depends on how many places a model has already seen.* A visit to a new place and a return to a known one are compared at
equal numbers of records, at camera traps, in satellite images of villages and of land use, and in slides of tumors from hospitals. All of its data are public.

| Folder | Study | What it holds |
|---|---|---|
| `sequential/`, `sites/`, `results/`, `notebooks/`, `dlcore/`, `dl.py` | 1 | the farm study (below) |
| [`iwildcam/`](iwildcam/) | 1 and 2 | camera traps. Study 1: the two chains and the 870 pairs. Study 2: same animals from known places, untouched locations, narrow and wide archives, curve, second image model, false alarms |
| [`satellite/`](satellite/) | 2 | land use (Functional Map of the World): two tests |
| [`poverty/`](poverty/) | 2 | village wealth (PovertyMap) |
| [`locked/`](locked/) | 2 | predictions fixed before the experiment: plan, predicted values, designs, code and results |
| [`hospitals/`](hospitals/) | 2 | tumors under the microscope: a forecast made from archives alone and posted before any visit is trained |
| [`paper/`](paper/) | 2 | figures, tables, statistics and Data S1 of the second manuscript, computed from the results above |

The two studies use the same 30 camera locations and the same archive of 12,000 images. For 10 of these locations the model with 200 images of the new location is the
same in the 870 pairs (study 1) and in the comparison with the same animals from known places (study 2).

## Registered tests

Every design, plan and script was committed before its models were trained. All outcomes are reported, whatever their direction.

| Study | Test | Registered in | Plan | Outcome |
|---|---|---|---|---|
| 1 | Farms H1, H2, H3 (H4 dropped, D4) | `a44d965` | `sequential/prelock_note.md` | supported |
| 1 | 870 pairs of camera locations | `197a218` | `iwildcam/code/SITEPAIRS_ANALYSIS_PLAN.md` | no pass criterion; +0.0118 |
| 2 | New place against the same animals from known places | `73a8e3c` | `iwildcam/code/SPECIES_CONTROL_PLAN.md` | confirmed |
| 2 | The same at untouched locations (H1) | `67be04c` | `iwildcam/code/OOD_VALIDATION_PLAN.md` | confirmed |
| 2 | Source chosen from five photographs (H2) | `67be04c` | same | not confirmed |
| 2 | Narrow and wide archives (H3a, H3b) | `f33b640` | `iwildcam/code/PLACES_TEST_PLAN.md` | confirmed |
| 2 | Both with a second image model | `e956f59` | `iwildcam/code/OVERNIGHT_PLAN.md` | confirmed |
| 2 | Land use, first test (F1, F2, F3) | `b5965f3` | `satellite/code/FMOW_PLAN.md` | F1 (below 0.01) and F2 confirmed, F3 not confirmed |
| 2 | Land use, larger archive (S1, S2) | `ff7e0f4` | `satellite/code/SIZE_PLAN.md` | S1 (below 0.01) confirmed; S2 confirmed with ResNet-50, not with ViT |
| 2 | Village wealth (P1, P2) | `3c20119`, Amendment 1 in `c280abf` | `poverty/code/POVERTY_PLAN.md` | confirmed |
| 2 | Predictions fixed before the experiment: villages V1 to V5, camera traps C1, whole network W1 and W2 | `7477f25` | `locked/PLAN.md` | V1, V2, V5, C1, W1 and W2 confirmed; V4 confirmed with ResNet-50, not with ViT; V3 (size of the advantages) not confirmed |
| 2 | Hospitals, forecast from archives before any visit (H1, H2, H3) | `5b26590`; forecast `024b0ab` | `hospitals/PLAN.md` | all three confirmed with both image models |

The camera curve was registered as a calibration. The sampling account (`paper/`) was made after the other tests and was not registered then. `locked/` put it to the test: the models were trained after its predictions had been committed (`7477f25`, 25 December 2026, 16:35 UTC+8). `hospitals/` did the same in a field that the account had never seen: the archives were trained first (`5b26590`, 29 December 2026, 01:31), the forecast made from them was committed (`024b0ab`, 02:06), and the visits were trained after that.

## The farm study

A pre-registered study of a **deploy–collect–retrain loop** for a durian leaf-disease detector running in a
progressive web app (SnapDurian), on new farms in Malaysia, 2026: Pahang → Penang → Johor (Bukit Gambir area) → Labis, Johor
(site order fixed by D13 and D15: Klang cancelled; Johor is site 3; Malacca fell through and Labis is site 4 and the last new farm).

After each field site the detector is retrained on everything collected so far and redeployed before the next
site. The study asks how much each update improves accuracy on the next, not-yet-visited farm, and how the
human correction effort changes as the model improves.

**The protocol is fixed in [`sequential/prelock_note.md`](sequential/prelock_note.md)** (with
[`sequential/seq_prelock.json`](sequential/seq_prelock.json)), committed before the first site was visited.
Every later change of plan is in [`sequential/deviations.md`](sequential/deviations.md) (D1–D17), recorded
before the data it affects exist. If this README disagrees with the prelock plus deviations, those win.

**Status (2026-11-28): data collection is complete** — four sites, all locked and scored; results in
[`results/summary.md`](results/summary.md). H1, H2 and H3 are supported; the pre-registered 640-vs-1280 rule did not favour 1280 (D6, D16). After the study the
product moved to 1280 input from v4, as the base for later versions; this is a product decision outside the D6 rule (D17).

## Camera traps: the first, retrospective analysis

The tests on camera traps in the table above were registered. They followed an earlier analysis that was not: it rebuilds the H3
comparison on camera traps with WILDS-iWildCam v2.0. Along two chains of
four camera locations, 200 corpus images are swapped for 200 images of a new location, and the model is scored on
the next location. A control repeats each swap with locations that were not chosen for it. This was designed after the
durian results were known. Its code, frozen design, results and logs are all in that folder; see
[`iwildcam/README.md`](iwildcam/README.md).

## Hypotheses (summary; exact criteria in the prelock and deviations)

| | Prediction | Test data |
|---|---|---|
| H1 | Each redeployed version beats the previous one on the next farm (mAP50 over core classes); primary criterion: mean of the paired differences over all new-farm sites > 0 (D7) | even-numbered trees, sites 2–4 |
| H2 | Box corrections per image are lower at the last new-farm site than at the first (v0 pre-labels) | all photographs of each site |
| H3 | Swapping old images for the same number of new-farm images beats the previous recipe (test of Ruigrok et al. 2023); 3 steps, scored at Penang, Johor, Labis (D13, D15) | even-numbered trees |
| H4 | *Dropped before any H4 data were collected (D4).* | – |

Exploratory, not part of the predictions: 640 vs 1280 input size (D6; shadow models in
[`sequential/shadow_models.md`](sequential/shadow_models.md)) and what the app told the grower per photo
(`dl.py farmer`).

A companion prospective test of farm-level generalisation uses the **odd-numbered trees** of the same visits
([durian-site-split](https://github.com/xiaolin200206/durian-site-split)); the two never share test images.

## Integrity chain

1. **Prelock** (this repository's first commit): v0 hashes, training recipe, evaluation rules, hypotheses.
2. **Version log** ([`sequential/versions_log.md`](sequential/versions_log.md)): the SHA-256 of every deployed
   version is committed before the site where it is first used. Shadow models: `sequential/shadow_models.md`.
3. **Per-site locks** (`sites/<site>/lock.json`): fingerprints of the test set, of all final labels and of the raw
   pre-labels; the SHA-256 of each lock is also e-mailed to the author on the day it is made.
4. **Scoring** (`dl.py score`) refuses to run if the test set, a model or the version log does not match.
5. **Deviations** (`sequential/deviations.md`): the prelock files are never edited.

## Layout

```
sequential/      prelock (protocol + JSON), version log, deviations, shadow models
sites/<site>/    site.json, steps.md (step-by-step guide), trees.csv, reports and lock
dlcore/          inference (server-identical pre-processing), metrics (Ultralytics-style AP50), helpers
dl.py            one command per step: status, rename, merge-qc, split, lock, score, qc, farmer, export-cea,
                 register, build-train, build-swap, pack-train, eval-folder, preview, summary, release, tidy
notebooks/       Colab: evaluator check against Ultralytics; training of versions, shadow and H3 models;
                 exploratory checks and the site figure
results/exploratory/  exploratory analyses for the paper (not pre-registered)
results/<site>/  scores, bootstrap replicates, QC and per-photo app results; results/summary.md
iwildcam/        camera traps: code, frozen designs, results, logs
satellite/       land use: code, frozen designs, results
poverty/         village wealth: code, frozen design, results, logs
locked/          predictions fixed before the experiment: plan, predicted values, designs, code, results
paper/           figures, tables, statistics and Data S1 of the second manuscript
data/, models/   local only (not committed): images, labels, ONNX files
```

## Running

```
pip install -r requirements.txt
python dl.py status
python dl.py register --version v0 --onnx freeze/v0/durian_11cls_640_v5.onnx   # puts v0 at models/v0.onnx
```

Then follow `sites/<site>/steps.md` for each site, in order. Scoring runs on CPU (ONNX Runtime). Training runs
in Colab with Ultralytics 8.4.182 (`notebooks/train_version_colab.ipynb`). The evaluator was checked against
Ultralytics validation of v0 (`notebooks/check_evaluator_colab.ipynb`); the checks and the diagnosis are in
`results/evaluator_check_v1_failed.json`, `results/evaluator_check_v2_failed.json` and `results/evaluator_diagnosis.json`
(D10–D12: implementation verified; the remaining difference is the pre-registered server pre-processing).

## Exploratory analyses (not pre-registered)

Run after the last site; inputs are the locked test sets and the scores above. Outputs in `results/exploratory/`:

- `paper_analyses.py all-class` → `all_class.md`: mAP50 over all classes present, H1 and H3 (H3 stays positive at every
  step; H1 at Johor is −0.005 because four classes there have 1–4 boxes).
- `paper_analyses.py per-tree` → `per_tree.md`: per-tree differences, exact sign-flip tests, leave-one-tree-out
  (pooled over 14 test trees: H1 12 positive, p = 0.006; H3 10 positive, p = 0.011).
- `paper_analyses.py ul-preproc` → `h1_ultralytics_preproc.md`: H1 with Ultralytics pre-processing, as promised in D12
  (pooled +0.104, 95% CI +0.080 to +0.149, against +0.107 with the server pre-processing).
- `notebooks/check_deployed_vs_reruns.ipynb` → `deployed_vs_reruns.md`: training arguments and merged_v5 validation
  curves of each deployed model and its re-runs (arguments identical; the deployed models are not higher in
  distribution).
- `notebooks/check_model_provenance.ipynb`: checks that every scored ONNX matches its registered hash and came from a
  complete run, and scores each on merged_v5 val.
- `notebooks/field_photo_value.ipynb`: corpus-only subsets C(n) vs C(1269) + k Pahang images, 3 seeds each, scored
  at Penang, Johor and Labis; results in `results/exploratory/field_photo_value.md` and model hashes in
  `results/exploratory/field_photo_models.md`.
- `notebooks/reproduce_from_zenodo.ipynb`: reviewer-style check. Downloads the public data (https://doi.org/10.5281/zenodo.24689335),
  clones this repository and recomputes every reported mAP50-core from the released predictions and labels; no Drive,
  corpus or weights needed.
- `notebooks/export_predictions.ipynb`: re-runs every scored model on the locked test photographs, saves per-image
  predictions (`.npz`) for the Zenodo deposit, and recomputes every recorded mAP50-core from them
  (`results/exploratory/predictions_manifest.csv`).
- `make_corpus_manifest.py`: SHA-256 manifest and class counts of the unreleased pre-study corpus
  (`results/corpus_manifest.csv`, `results/corpus_manifest_summary.json`).
- `notebooks/public_only_replication.ipynb`: replicates the loop from the released farm data only (no corpus); results in
  `results/exploratory/public_replication.md` and model hashes in `results/exploratory/public_replication_models.md`.
- `notebooks/site_mosaic.ipynb`: the paper's site figure (one photograph per farm with its final labels).
- `list_gps.py` writes photo positions to `data/gps/` only (git-ignored; growers' locations stay private).

## Data and model availability

- All photographs from the four farms (training and test trees, every class, rare classes included), final labels,
  raw pre-labels, per-version predictions and all scores will be released with the paper. Growers agreed verbally to
  photography and to public release for research; locations are reported at district level only.
- The pre-study corpus (merged_v5) is not released (commercial reasons). A manifest with the SHA-256 of every image
  and label file, class counts and sources is public; the corpus can be shared with reviewers and, after publication,
  on request for non-commercial research.
- From v4 the app serves a 1280-input model, and later versions start from the 1280 configuration (D17). v0–v3, the
  study versions, are all 640.
- Weights of the deployed versions are **not** released (commercial reasons). Their SHA-256 are public here and
  the files can be provided confidentially to editors and reviewers for verification.
- The offline replication on GWHD 2021 that the prelock planned (section 8) was not carried out. The camera-trap and satellite tests
  took its place.
- iWildCam and Functional Map of the World are public through WILDS, and so is PovertyMap (a copy at Hugging Face,
  `1aurent/PovertyMap`, was used). Their images are not copied here.

## License

The code and the results in this repository are released under the [MIT license](LICENSE). The public image collections keep their own licenses. Model weights and the older photograph archive are not part of the repository.

---

### 作者用：每一站的顺序（详细的看 `sites/<站>/steps.md`）

1. 出发前：`python dl.py status`，这一站要用的版本已经登记、已经 push；影子模型的哈希已经写进 shadow_models.md。
2. 现场：按走的顺序给树编号；填 `sites/<站>/trees.csv`（每棵树的开始和结束时间）。
3. 回来：服务器导出 → `rename` → Roboflow 逐框 QC（D5 规则）→ `merge-qc` → `split` → `lock`（commit + push + 发邮件）
   → `score`（带上 1280 影子和 H3 的模型）→ `qc` → `farmer` → commit `results/`。
4. 训练下一版：`pack-train` → Colab 训练 → `register` → **commit + push 之后**才去下一站。
   研究结束后（D17）：产品从 v4 起用 1280；v5 起的新版本用 `build-train --imgsz 1280 --batch 8`，后续研究另写 prelock。
   同一份数据顺便训 1280 影子和 H3 的模型（`dl.py status` 会显示还差哪些）。
