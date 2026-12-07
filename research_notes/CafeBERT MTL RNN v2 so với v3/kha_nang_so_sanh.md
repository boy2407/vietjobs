# Can CafeBERT MTL RNN (hidden 256) on v2 and on v3 be compared fairly?

Scope: the same architecture trained twice, differing in the data split set.

- v2 run: `dl-mtl-caf-rnn-b01-cw-s42-v2`, trained on `data/processed/splits`.
- v3 run: `dl-mtl-cafebert-rnn-sal17chunk-h256-s42`, trained on `data/processed/splits-sal17-11c`.

Every number comes from a file in the repository, which is named next to it. Paths are relative to the repo root. For `test`, only recorded aggregate metrics and metadata were used; no `test.csv` and no `predictions_test.parquet` was opened. The paired ext37k analysis is new. It was run read-only by `/private/tmp/claude-501/-Users-admin-Documents-TrNghia-VietJob-vietjobs/c743c1fa-da4f-4395-93d5-b64726229ca7/scratchpad/ext_paired.py`, and its output is in `ext_paired_out.json` in the same folder. Below it is cited as *[ext_paired]*.

Name trap: the `-v2` suffix in `dl-mtl-caf-rnn-b01-cw-s42-v2` is the T17 loss version, not data v2 — [tasks/T31-so-sanh-v2-v3.md](../../tasks/T31-so-sanh-v2-v3.md) line 9.

## 1. How do the v2 and v3 test sets differ (recorded metadata only)?

### Takeaway
The two test sets are different samples from different populations. v2 test has 9,541 rows drawn from 47,707, and 29 % of them carry no salary. v3 test has 6,056 rows drawn from 30,279. Every v3 row carries a salary, and the rows that conflict on the label across the 17 columns were removed before the split. Class shares are close but not identical. Neither test set is a subset of the other.

### Cited Findings
- **v2 split sizes**: train / dev / test = 34,354 / 3,812 / 9,541 rows. Test has 9,145 groups and 6,773 salary-disclosed rows, 16 categories. Seed 20260826, 0 groups straddling splits — [data/processed/manifest.json](../../data/processed/manifest.json) (`splits`, `groups_straddling_splits`).
- **v3 split sizes**: train / dev / test = 21,801 / 2,422 / 6,056 rows, with 15,201 / 2,414 / 5,963 groups. `kept_rows` 30,279, `dropped_17col_conflict` 5,220, same seed and scheme — [data/processed/splits-sal17/build_meta.json](../../data/processed/splits-sal17/build_meta.json).
- **Metadata defect found**: `data/processed/splits-sal17-11c/manifest.json` still lists the **v2** split counts (train 34,354 / dev 3,812 / test 9,541, `salary_disclosed` 24,622 / 2,698 / 6,773). It differs only by an added `derived_from` key. The writer copies the base manifest and adds 7 column dtypes — [scripts/build_sal17_11c_split.py](../../scripts/build_sal17_11c_split.py) `write_manifest`, lines 45–58. The authoritative v3 counts are in `splits-sal17/build_meta.json` and `artifacts/eda/ch3-v3.json`, not in that manifest.
- **Salary disclosure**: v2 train / dev / test / total = 71.67 % / 70.78 % / 70.99 % / 71.46 %; v3 = 100 % in every split — [tasks/T31-so-sanh-v2-v3.md](../../tasks/T31-so-sanh-v2-v3.md) §3. v2 test salary metrics are scored on 6,773 rows, v3 test on 6,056 — `artifacts/<run>/metrics_test.json`, key `metrics_sal.n`.
- **Class shares** are pooled over all three splits, not per test set. They are close: the largest class is 17.22 % on v2 and 17.46 % on v3. The largest relative shift is `công_nghệ_thông_tin_kỹ_thuật_số`, 3.99 % on v2 and 3.31 % on v3 — [tasks/T31-so-sanh-v2-v3.md](../../tasks/T31-so-sanh-v2-v3.md) §3, 16-class table.
- **The v3 splits differ in class shares**: χ² 414.44 (p 3.3e-69), PSI train–dev 0.0739, PSI train–test 0.0645 — [artifacts/eda/ch3-v3.json](../../artifacts/eda/ch3-v3.json).
- **v3 test holds almost no reposts**. Rows in groups with more than one row: train 11,788, dev 16, test 186. Rows per group: 1.43 / 1.00 / 1.02 — [artifacts/eda/ch3-v3.json](../../artifacts/eda/ch3-v3.json) `rows_in_multi_row_groups`; [tasks/T29-khai-niem-khoa-hoc.md](../../tasks/T29-khai-niem-khoa-hoc.md) log 2026-12-02. For v2 test, the manifest gives 9,541 rows over 9,145 groups — [data/processed/manifest.json](../../data/processed/manifest.json).
- **No-model floors** are scored on dev, never on test. Majority-class macro-F1 is 0.0214 on v2 dev and 0.0203 on v3 dev. Global-median salary MAE is 5.696 on v2 and 5.586 on v3 — [artifacts/eda/summary.json](../../artifacts/eda/summary.json) `floors`; [artifacts/eda/floors-sal17-11c.json](../../artifacts/eda/floors-sal17-11c.json).
- **The salary distribution is nearly the same**. Mean `salary_mid` is 15.575 on v2 and 15.567 on v3 (million VND). Test-split mean: 15.773 on v2, 15.861 on v3. p10 is 8.0 on v2 and 8.5 on v3; the other percentiles match — [tasks/T31-so-sanh-v2-v3.md](../../tasks/T31-so-sanh-v2-v3.md) §3.

### Inferences
- From the rows-per-group figures: v3 test is the less repost-heavy test set. Under the two-stage group split, the big repost groups went mostly to v3 train (rows per group 1.43).
- The v2 test "difficulty" and the v3 test "difficulty" are not the same quantity. Even before any model is trained, the class mix, the salary subset and the repost structure all differ.

### Gaps
- No per-class count for v2 test alone or v3 test alone is recorded. T31 pools the three splits. I did not compute one, because that would mean reading `test.csv`.

## 2. What did v3 cleaning remove, and was it applied to test too?

### Takeaway
Yes. Both filters ran on the whole 47,707-row corpus **before** the split, so v3 test is cleaner by construction. It contains no 17-column label-conflict rows and no undisclosed-salary rows. On v2, the same model scores far lower on near-duplicate rows inside test. Removing hard rows from test can therefore raise the score without any change to the model.

### Cited Findings
- **The definition**: from `load_raw().drop_duplicates()` (47,707 rows), every row whose 17 non-label columns are identical to another row's is dropped when `category` differs (`n_conf > 1`). Then only rows with `salary_disclosed == 1` are kept. Only after that come `clean` and `two_stage_split` — [scripts/build_sal17_split.py](../../scripts/build_sal17_split.py) lines 24–33.
- **Counts**: 5,220 conflict rows were dropped: 3,814 with a salary and 1,406 without. 12,208 non-conflict rows were dropped for having no salary. 47,707 − 5,220 − 12,208 = 30,279. Conflict-group sizes: 2-row groups hold 4,576 rows, 3-row groups 597, 4-row groups 40, 7-row groups 7 — [tasks/T31-so-sanh-v2-v3.md](../../tasks/T31-so-sanh-v2-v3.md) §1.
- **The filter is strict**: it removes **all** members of a conflict group, not just the minority label. After it, 10,104 v3 train rows still sit in `group_id` groups with two or more labels (looser definition, not removed) — [tasks/T23-split-sal17.md](../../tasks/T23-split-sal17.md) log 2026-11-24.
- **The author accepted the re-split of test** as an exception. "Nothing in `docs/04-results.md` is comparable to runs on this set" — [tasks/T23-split-sal17.md](../../tasks/T23-split-sal17.md); AGENTS.md Rule 5 item 7.
- **v2 evidence that hard rows lower the score** (same v2 model, its own test, aggregate only). All 9,541 rows: macro-F1 0.6278. "Clean" part (8,452 rows, no ≥ 90 % near-duplicate in train): 0.6488. Near-duplicate part (1,089 rows): 0.4511. Salary MAE is the reverse: 3.923 on all rows, 4.109 on clean, 2.552 on near-duplicates — [artifacts/dl-mtl-caf-rnn-b01-cw-s42-v2/metrics_test_clean.json](../../artifacts/dl-mtl-caf-rnn-b01-cw-s42-v2/metrics_test_clean.json); [tasks/T21-trung-gan-test-train.md](../../tasks/T21-trung-gan-test-train.md). The dev pattern is the same: 0.6322 on all, 0.6506 on clean, 0.4596 on near-duplicates — `metrics_dev_clean.json`.
- **Near-duplicates carry noisy labels**: only 30.6 % of near-duplicate test/train pairs share the label. 82.8 % share the salary — [tasks/T21-trung-gan-test-train.md](../../tasks/T21-trung-gan-test-train.md).
- **v3 also changed the input text**. Eight extra masked fields are joined to the end of `requirements_masked`, and every v3 row got extra text. Median word count of the salary input: 201 on v2, 315 on v3 (unsegmented) — [tasks/T31-so-sanh-v2-v3.md](../../tasks/T31-so-sanh-v2-v3.md) §1–§3; [tasks/T23-split-sal17.md](../../tasks/T23-split-sal17.md).
- **The run configs differ beyond the data**: v3 has `chunked: true` (postings longer than 512 tokens are split into chunks instead of cut), and v2 has no such key. Every other hyper-parameter is identical: hidden 256, conv 64, lr 3e-4, 80 epochs, patience 12, `last4`, `cw_mode` effective with β 0.999, label smoothing 0.05, `alpha_sal` 5.0, `beta_sal` 0.1, cuda, seed 42 — diff of `artifacts/dl-mtl-caf-rnn-b01-cw-s42-v2/config.json` and `artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/config.json`. The extra `resume: true` on v3 is a run-control flag.

### Inferences
- The conflict filter removes rows whose label is contested by construction. The v2 near-duplicate slice scores 0.45 against 0.65 on the clean slice. So a v3 test score close to, or above, the v2 test score does not show that v3 training made a better model. Part or all of it may come from a test set with the hard rows taken out.
- The run-level contrast is not "data only". It bundles: (i) different train rows, (ii) cleaner and salary-only test rows, (iii) 11-column versus 3-column input text, and (iv) chunking versus truncation.

### Gaps
- Near-duplicates of v3 test against v3 train are not measured. T21 exists only for v2. The Chapter 3 log lists "⛔ T21 on v3" — [tasks/T29-khai-niem-khoa-hoc.md](../../tasks/T29-khai-niem-khoa-hoc.md) line 44. So the v2 "clean" score (0.6488) cannot be matched to an equally defined v3 slice.
- No score for the v2 model on the v2 test rows that would survive the v3 filters (conflict-free and salary-disclosed) is recorded. That would be the closest like-for-like test comparison, and it would need a new `--confirm-test` scoring step.

## 3. Could v2 test rows sit in v3 train, or the reverse?

### Takeaway
Yes, by construction. Both sets come from the same 47,707 rows, and the group-stratified split was redrawn over a different set of groups. Group overlap between the two set *versions* is measured: 23,578 `group_id` appear in both. The specific v2 test ∩ v3 train overlap is not measured anywhere in the repository.

### Cited Findings
- "Hai tập không phải tập con của nhau. 23.578 `group_id` có mặt ở cả hai bộ, nên một tin có thể nằm ở `train` bên này và `test` bên kia" (the two sets are not subsets of each other; 23,578 `group_id` are in both, so one posting can be in train on one side and in test on the other) — [tasks/T31-so-sanh-v2-v3.md](../../tasks/T31-so-sanh-v2-v3.md) §4 item 1.
- `two_stage_split` calls `group_stratified_split(df, seed=...)` on whatever frame it receives. Stage 2 uses `seed + 1` — [src/vietjobs/dataset.py](../../src/vietjobs/dataset.py) lines 232–256. v3 calls it on the 30,279-row frame — [scripts/build_sal17_split.py](../../scripts/build_sal17_split.py) line 33.

### Inferences
- The seed is the same, but the group list is different (30,279 rows against 47,707). So the permutation, and with it each group's split assignment, is redrawn. A sizeable share of v2-test groups can be expected in v3 train, and the reverse. This is an inference from the code, not a count.
- Consequence: a v3 model scored on v2 test, or a v2 model on v3 test, would be partly scored on its own training rows. Cross-scoring the two test sets is not a valid fix.

### Gaps
- No count of v2-test groups that land in v3 train/dev, or of v3-test groups in v2 train/dev, was found. It is computable from the `group_id` columns of the two sets of CSVs. I did not compute it, because it needs opening both `test.csv` files, which this task forbids.

## 4. ext37k: is it shared and independent, and what does a paired comparison say?

### Takeaway
ext37k is the only common yardstick. It is the same source file for both runs, and neither run trained on it. However, the de-duplicated frames differ by a few rows: 6,111 and 2,812 strict on v2, 6,114 and 2,814 on v3. Full per-row ext predictions exist only for v3. For v2, only a 1,000-row sample with ids exists, and 600 of its rows can be paired with v3. On those 600 rows, category shows **no detectable difference**: McNemar p = 0.815, and the macro-F1 difference is +0.0077 with 95 % CI [−0.0350, +0.0478]. Salary MAE is **worse on v3** by 0.807 million, CI [0.495, 1.109]. Recorded evidence points to a cause outside the training data: the input mismatch between 11-column training and 3-column ext text.

### Cited Findings
- **The source**: `data/external/vietjobs37k/ext37k-sal.csv`, 6,161 rows when read with pandas (my count). Its `source` column: topcv 3,409, careerviet 2,611, job3s 87, vieclam24h 54. `id` is not unique (300 duplicate ids). `(id, job_title)` is unique *[ext_paired / read of ext37k-sal.csv]*.
- **Independence**: ext rows that are reposts of our corpus are removed by `external.overlap_mask` (exact hash, or same title with description Jaccard ≥ 0.5) against **that run's own** train/dev/test — [scripts/score_t23_mtl_rnn.py](../../scripts/score_t23_mtl_rnn.py) `ext37k()` lines 79–88; [src/vietjobs/external.py](../../src/vietjobs/external.py) `OurIndex`; [docs/10-danh-gia-ngoai.md](../../docs/10-danh-gia-ngoai.md) §2.1. The measured overlap on the 37K test file was 69 of 3,778 (1.83 %). docs/10 calls this de-duplication a **lower bound**, since fully rewritten posts are not caught — [docs/10-danh-gia-ngoai.md](../../docs/10-danh-gia-ngoai.md) §2.1, §6.
- **Frame sizes**: v2 run 6,111 salary rows / 2,812 strict; v3 run 6,114 / 2,814 — `artifacts/<run>/external_37k/metrics.json`, keys `metrics_sal.n` and `metrics_cat_strict.n`; [tasks/T31-so-sanh-v2-v3.md](../../tasks/T31-so-sanh-v2-v3.md) §4.
- **Label quality**: ext category labels are machine-made "silver" labels. The 60 → 16 crosswalk is still `draft`, not reviewed. Salary is silver, with precision 97.0 % — [docs/10-danh-gia-ngoai.md](../../docs/10-danh-gia-ngoai.md) lines 13, 24, 258.
- **Recorded full-ext numbers**, unpaired:

  | | v2 `dl-mtl-caf-rnn-b01-cw-s42-v2` | v3 `dl-mtl-cafebert-rnn-sal17chunk-h256-s42` |
  |---|---|---|
  | strict macro-F1 (n) | 0.6090 (2,812) | 0.6291 (2,814) |
  | strict accuracy | 0.6405 | 0.6606 |
  | MAE, million (n) | 5.215 (6,111) | 5.994 (6,114) |
  | R² log | 0.380 | 0.093 |
  | Spearman ρ | 0.668 | 0.646 |

  Sources: [artifacts/dl-mtl-caf-rnn-b01-cw-s42-v2/external_37k/metrics.json](../../artifacts/dl-mtl-caf-rnn-b01-cw-s42-v2/external_37k/metrics.json); [artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/external_37k/metrics.json](../../artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/external_37k/metrics.json); `docs/04-results.md` line 1015.
- **Saved per-row ext predictions**:
  - v2: only `external_37k/sample1k/predictions.parquet`, 1,000 rows with `id` and `job_title`. Drawn from the 2,812 strict rows with `random_state=20260826` — [scripts/analyze_ext37k_1k.py](../../scripts/analyze_ext37k_1k.py) lines 56–59. Recorded sample macro-F1 0.6129 and MAE 5.571 — `sample1k/metrics.json`.
  - v3 h256: `external_37k/predictions.parquet`, 6,114 rows **without** an id column — [scripts/t30_ext37k.py](../../scripts/t30_ext37k.py).
- **How I paired them** *[ext_paired]*:
  1. The v3 h100 run uses the identical frame. Its truth columns equal h256's row for row (`frames_identical_truth: true`).
  2. Replaying the h100 sample1k draw from `t26_ext37k_1k_v3.py` (strict and salary rows, `sample(1000, random_state=20260826)`) on the h256 frame recovers positions. Their truth matches h100 `sample1k` in all 1,000 rows.
  3. h100's full-frame predictions at those positions match its sample1k predictions: category agreement 1.0, salary max abs diff 0.0107 (cuda vs cpu).
  4. That gives `(id, job_title)` for 1,000 v3 h256 rows. 600 of them are also in the v2 sample, and their labels and salaries agree on all 600.
- **The two recorded numbers reproduce** *[ext_paired]*: v3 full strict macro-F1 0.62905, and v2 sample macro-F1 0.61291.
- **Paired results on 600 ext rows** *[ext_paired]*. Bootstrap B = 10,000, seed 20260826:
  - **Accuracy**: v2 0.6483, v3 0.6533. McNemar exact: v2 right / v3 wrong 35, v2 wrong / v3 right 38, two-sided p = 0.815.
  - **Macro-F1**: v2 0.6088, v3 0.6164. Difference v3 − v2 = +0.0077, 95 % CI [−0.0350, +0.0478]. Share of resamples with difference ≤ 0: 0.370. Per-run CI: v2 [0.5485, 0.6539], v3 [0.5498, 0.6661].
  - **MAE** (million): v2 5.680, v3 6.487. Difference +0.807, CI [0.495, 1.109], so v3 is worse.
- **Bootstrap width of macro-F1 at ext size** *[ext_paired]*, B = 2,000:
  - n = 2,814 (v3 full strict): CI [0.5997, 0.6539], width 0.054.
  - n = 1,000 (v2 sample): CI [0.5721, 0.6472], width 0.075.
- **Input-mismatch evidence**: ext37k has only the 3 text columns, without the 8 extra fields — [docs/10-danh-gia-ngoai.md](../../docs/10-danh-gia-ngoai.md) §4.1 line 258. On v3 dev, dropping the 8 fields from the same h256 model moves MAE 3.480 → 5.046, R² log 0.667 → 0.234, and macro-F1 0.6425 → 0.6234 — [tasks/T30-mtl-rnn-h256.md](../../tasks/T30-mtl-rnn-h256.md) log 2026-12-02; `logs/t30-dev3cot-h256.txt`. This is the same direction as the v3 ext salary drop: R² log 0.093 on v3 against 0.380 on v2.

### Inferences
- On category, the ext comparison supports only "no detectable difference". The full-ext gap in the table is +0.020 macro-F1, unpaired. That is well inside one bootstrap width at n = 2,814 (0.054). On the paired 600 rows, the CI spans zero by about ±0.04.
- On salary, the paired difference is significant against v3. It cannot be credited to the training data, because the v3 model reads, at ext time, inputs it never saw in training (3 columns instead of 11). It is a data-plus-input-format effect, not a cleaning effect.
- Pairing on 600 rows is the best available. The sample is the intersection of two random 1,000-row draws from nearly identical frames, so it should be close to a random ext subset. A full 2,812-row pairing would need v2 per-row predictions for the whole frame, which are not saved.

### Gaps
- Full-frame v2 ext predictions do not exist. A full paired test needs re-running inference, which is out of scope here.
- The few ext rows that differ between the two frames (3 strict rows, 3 salary rows net) could not be identified without rebuilding the frames. Rebuilding calls `OurIndex`, which reads `test.csv`.

## 5. Seeds and noise

### Takeaway
Both runs are a **single seed (42)**. No multi-seed result exists for MTL RNN on either version. In related CafeBERT families, seed alone moves dev macro-F1 by up to 0.016. On ext37k it moves macro-F1 by up to 0.074. A single-seed v2-vs-v3 difference of 0.02 on ext is therefore within measured seed noise.

### Cited Findings
- **Seed plan**: the RNN structures on v3 ran at seed 42 only; the Dense structures at seeds 42–46 — [tasks/T23-train-lai.md](../../tasks/T23-train-lai.md) line 16. Both configs have `seed: 42` — `config.json` of both runs.
- **v3 MTL Dense CafeBERT (chunked), 5 seeds**:
  - Dev macro-F1: 0.6233 / 0.6312 / 0.6256 / 0.6256 / 0.6235 (range 0.0079).
  - Test macro-F1 (test-informed): 0.6161 / 0.6255 / 0.6183 / 0.6156 / 0.6125 (range 0.0130).
  - **Ext strict macro-F1: 0.5177 / 0.5317 / 0.5456 / 0.5417 / 0.5919 (range 0.0742)**.
  - Ext MAE: 5.14 / 6.32 / 5.68 / 5.77 / 6.10.
  - Source: `docs/04-results.md` rows `dl-mtl-cafebert-dense-sal17chunk-s42..s46` (dev, `-test`, `-ext37k`).
- **v2 CafeBERT single-task RNN (h100) category, seeds 42–44, dev macro-F1**: 0.6172 / 0.6223 / 0.6060 (range 0.0163). The salary versions, MAE 3.89 / 3.84 / 3.84 — `docs/04-results.md` rows `dl-cat-cafe-rnn-ce-s4{2,3,4}`, `dl-sal-cafe-rnn-s4{2,3,4}`.
- **v2 MTL Dense CafeBERT, seeds 42–44, dev macro-F1**: 0.6175 / 0.6126 / 0.6009 (range 0.0166) — `docs/04-results.md` rows `dl-mtl-cafe512-a5-e80-s4{2,3,4}`.
- **v3 Dense category CafeBERT**, dev mean ± sd over 5 seeds: 0.6231 ± 0.0047 — [tasks/T23-train-lai.md](../../tasks/T23-train-lai.md) log 2026-11-25.
- **Device noise (Rule 13)**: on `mps`, the same seed gives macro-F1 anywhere in 0.6012–0.6041 across eight runs. On `cpu` it gives one number. Differences below 0.003 between `mps` runs are noise — AGENTS.md Rule 13 item 5. Both runs here are `cuda` — `config.json` `device`.
- **Same-data reference on v3**, same seed: h100 → h256 changes test macro-F1 0.6174 → 0.6262 and ext 0.6206 → 0.6291 — `docs/04-results.md` lines 1015–1016 and rows `dl-mtl-cafebert-rnn-sal17chunk-s42-test/-ext37k`; [tasks/T30-mtl-rnn-h256.md](../../tasks/T30-mtl-rnn-h256.md).

### Inferences
- The ext seed spread (0.074) is larger than the ext bootstrap width (0.054). Seed variance is the dominant noise source on ext for this model family. A one-seed-per-version comparison cannot separate a data effect from seed luck on ext.
- The test numbers, v2 0.6278 (9,541 rows) and v3 0.6262 (6,056 rows) — `metrics_test.json` of the two runs — are not comparable at all (sections 1–3). Their difference (0.0016) is also below every seed range listed above.
- What the comparison supports:
  - **(a) Each version's own test**: only a statement about each model on its own population, with the v3 number labelled test-informed (`docs/04-results.md` line 1016). No "v3 is better or worse" claim, because population, difficulty, salary subset and input all differ.
  - **(b) The shared ext set**: a descriptive comparison. Category shows no detectable difference (paired 600 rows, single seed). Salary is worse for the v3-trained model, explained at least in part by the 11-column versus 3-column input mismatch. Neither is attributable to "data cleaning" alone.

### Gaps
- Seed variance for MTL **RNN** specifically is not measured on either version; the figures above come from sibling Dense and single-task RNN runs.
- cuda run-to-run nondeterminism for the same seed is not measured. Rule 13 measures only `mps` against `cpu`.
- Nothing in the repo isolates the data effect, for example a v3 model trained with 3-column input and `chunked` off, or a multi-seed pair.
