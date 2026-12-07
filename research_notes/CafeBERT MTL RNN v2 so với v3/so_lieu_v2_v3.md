# CafeBERT MTL RNN (hidden 256): split v2 vs split v3, measured numbers

All paths are relative to the repo root `/Users/admin/Documents/TrNghia/VietJob/vietjobs/`.
`A/` = `artifacts/`. Shorthands used below:
- **R2** = `dl-mtl-caf-rnn-b01-cw-s42-v2` (split v2, `data/processed/splits`)
- **R3** = `dl-mtl-cafebert-rnn-sal17chunk-h256-s42` (split v3, `data/processed/splits-sal17-11c`)

Numbers marked *(computed)* were computed in this session, read-only, from saved per-row prediction files (script kept in the session scratchpad, not in the repo). Every other number is copied from the file and key named next to it.

## Q1. Which runs are they, and what differs besides the data?

### Takeaway
R2 and R3 are the only CafeBERT MTL RNN runs with hidden=256 / conv 64 / last4 / effective class weighting. All 22 training hyper-parameters match. **But there are two input differences besides the row set:** (a) R3 uses `chunked=True`: long postings are split into 512-token chunks and joined, with no length cap. R2 cuts at 512. (b) R3's split v3 has 8 extra fields appended to `requirements_masked`, so the model reads 11 fields. R2 reads 3. Software versions also differ. So "v2 vs v3" is really "v2 data, 3 fields, cut at 512" vs "v3 data, 11 fields, chunked".

### Cited Findings
- R2 config: hidden=256, conv_channels=64, lr=0.0003, epochs=80, patience=12, batch=256, max_len=512, last4=True, class_weight=True, cw_mode=effective, cw_beta=0.999, label_smoothing=0.05, alpha_sal=5.0, beta_sal=0.1, dropout=0.3, spatial_dropout=0.2, weight_decay=0.01, clip=1.0, branches=both, head=rnn, pre_hidden=0, seed=42, device=cuda — [A/dl-mtl-caf-rnn-b01-cw-s42-v2/config.json](artifacts/dl-mtl-caf-rnn-b01-cw-s42-v2/config.json)
- R3 config: identical values for every key above, plus `chunked: true` and `resume: true`. Neither key exists in R2 — [A/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/config.json](artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/config.json)
- Neither config.json records the split directory. The split is set by the env var `VIETJOBS_SPLITS` (`SPLIT_DIR = PROCESSED_DIR / (SPLIT_TAG or "splits")`) — [src/vietjobs/config.py](src/vietjobs/config.py) lines 13–14. Evidence of which split each run used: dev n=3,812 for R2 vs 2,422 for R3 (`metrics.json` → `metrics_cat.n`), and test n=9,541 vs 6,056 (`metrics_test.json` → `n_test`).
- Chunking: "postings longer than `max_len` split into chunks"; for RNN, "every chunk's tokens joined into one sequence, no length cap" — [tasks/T23-train-lai.md](tasks/T23-train-lai.md) rows T23.5c and T23.7, log 2026-11-25.
- 11 fields: "8 labelled extra fields appended to `requirements_masked` (+ `_seg`)" — [tasks/T23-split-sal17.md](tasks/T23-split-sal17.md) log 2026-11-24. Also AGENTS.md Rule 5 item 7 ("masked family, 11 columns joined"). The `04-results.md` row for R3 still says `title+desc+req` (line 1014). That label is literal: the extra fields sit inside the `req` column.
- T30 states R3 is the same as the chosen h100 model `dl-mtl-cafebert-rnn-sal17chunk-s42` except `--hidden 100→256` and `--conv-channels 50→64`, "như CafeBERT cũ" (= R2's values) — [tasks/T30-mtl-rnn-h256.md](tasks/T30-mtl-rnn-h256.md) Decision 1 and log 2026-12-02.
- Environment. R2: python 3.12.14, torch 2.14.0+cu130, numpy 2.5.3, pandas 3.0.6, sklearn 1.9.1, git_sha 060a0ed6 (dirty), RTX 4090 (vast dot-20). R3: python 3.12.16, torch 2.14.1+cu132, numpy 2.5.5, pandas 3.1.2, sklearn 1.9.1, git_sha "uncommitted", RTX 5080 (vast dot-30) — `metrics.json` → `env` in each run dir; machines from [vast/dot-20-mtl-v2-train-cham.md](vast/dot-20-mtl-v2-train-cham.md) and [tasks/T30-mtl-rnn-h256.md](tasks/T30-mtl-rnn-h256.md) Decision 4.
- Training trajectory. R2: best_epoch (cat) 21, best_epoch_sal 30, epochs_run 42 (early stop), 6,888.1 s. R3: best_epoch 19, best_epoch_sal 78, epochs_run 80 (ran to the cap; T30 notes MAE was still falling at epoch 78), 12,715.6 s — `metrics.json` keys `best_epoch`, `best_epoch_sal`, `epochs_run`, `seconds`.
- A different run, `dl-mtl-caf-rnn-b01-cw-s42` (no `-v2`), is also h256 on v2. It has no `last4`, `cw_mode`, `cw_beta` or `label_smoothing` key (old loss), so it is not the matched pair — [A/dl-mtl-caf-rnn-b01-cw-s42/config.json](artifacts/dl-mtl-caf-rnn-b01-cw-s42/config.json).

### Inferences
- R3 ran 80 epochs and hit the cap. R2 stopped early at 42. So R3's salary head got more training. This is a confound for the salary comparison.
- Any v2→v3 difference mixes three changes: row set/labels, 8 extra input fields, and chunking. A fourth, smaller one is library/GPU versions.

### Gaps
- No run exists that isolates the data change alone, e.g. v3 rows with 3 fields cut at 512, or v2 with chunking.
- `resume: true` in R3 means training was resumed from a checkpoint. I found no record of where or why.

## Q2. Dev / test / ext numbers, side by side

### Takeaway
On their own dev and test sets, R3 scores higher on almost every metric except RMSE and R² raw. On ext37k (nearly the same rows for both), R3 classifies slightly better (strict macro-F1 0.6291 vs 0.6090) but predicts salary clearly worse (MAE 5.994 vs 5.215, R² log 0.093 vs 0.380). Dev and test are **different row sets** under v2 and v3, so those columns cannot be compared directly.

### Cited Findings

**Category**

| Set | Metric | R2 (v2) | R3 (v3) | Source key |
|---|---|---|---|---|
| dev | n | 3,812 | 2,422 | `metrics.json` → `metrics_cat.n` |
| dev | f1_macro | 0.632231 | 0.642529 | `metrics.json` → `metrics_cat.f1_macro` |
| dev | f1_macro_no_junk | 0.660949 | 0.676386 | `metrics_cat.f1_macro_no_junk` |
| dev | accuracy (= f1_micro) | 0.660546 | 0.677539 | `metrics_cat.accuracy` |
| dev | f1_weighted | 0.657616 | 0.677047 | `metrics_cat.f1_weighted` |
| test | n | 9,541 | 6,056 | `metrics_test.json` → `metrics_cat.n` |
| test | f1_macro | 0.627821 | 0.626205 | `metrics_test.json` → `metrics_cat.f1_macro` |
| test | f1_macro_no_junk | 0.663580 | 0.665287 | `metrics_cat.f1_macro_no_junk` |
| test | accuracy | 0.668169 | 0.668428 | `metrics_cat.accuracy` |
| test | f1_weighted | 0.666220 | 0.668147 | `metrics_cat.f1_weighted` |
| ext (strict) | n | 2,812 | 2,814 | `external_37k/metrics.json` → `metrics_cat_strict.n` |
| ext (strict) | f1_macro | 0.609047 | 0.629053 | `metrics_cat_strict.f1_macro` |
| ext (strict) | f1_macro_no_junk | 0.647497 | 0.658086 | `metrics_cat_strict.f1_macro_no_junk` |
| ext (strict) | accuracy | 0.640469 | 0.660625 | `metrics_cat_strict.accuracy` |
| ext (strict) | f1_weighted | 0.639511 | 0.662020 | `metrics_cat_strict.f1_weighted` |

**Salary** (VND scale in million đồng, `_trieu`; R² on log1p and on raw scale)

| Set | Metric | R2 (v2) | R3 (v3) | Source key |
|---|---|---|---|---|
| dev | n | 2,698 | 2,422 | `metrics.json` → `metrics_sal.n` |
| dev | MAE (tr) | 3.700055 | 3.480393 | `metrics_sal.mae_trieu` |
| dev | RMSE (tr) | 7.251244 | 7.284292 | `metrics_sal.rmse_trieu` |
| dev | MAPE | 0.234296 | 0.216560 | `metrics_sal.mape` |
| dev | R² log | 0.604030 | 0.666690 | `metrics_sal.r2_log` |
| dev | R² raw | 0.496473 | 0.486803 | `metrics_sal.r2_raw` |
| dev | within 10 % | 0.330986 | 0.358382 | `metrics_sal.within_10pct` |
| dev | within 20 % | 0.590437 | 0.604872 | `metrics_sal.within_20pct` |
| dev | within 3 tr | 0.636768 | 0.653179 | `metrics_sal.within_3_trieu` |
| test | n | 6,773 | 6,056 | `metrics_test.json` → `metrics_sal.n` |
| test | MAE (tr) | 3.923431 | 3.846792 | `metrics_sal.mae_trieu` |
| test | RMSE (tr) | 10.022652 | 10.911386 | `metrics_sal.rmse_trieu` |
| test | MAPE | 0.237267 | 0.225462 | `metrics_sal.mape` |
| test | R² log | 0.603031 | 0.642130 | `metrics_sal.r2_log` |
| test | R² raw | 0.329177 | 0.322879 | `metrics_sal.r2_raw` |
| test | within 10 % | 0.320685 | 0.351222 | `metrics_sal.within_10pct` |
| test | within 20 % | 0.576702 | 0.603203 | `metrics_sal.within_20pct` |
| test | within 3 tr | 0.622029 | 0.637384 | `metrics_sal.within_3_trieu` |
| ext | n | 6,111 | 6,114 | `external_37k/metrics.json` → `metrics_sal.n` |
| ext | MAE (tr) | 5.214664 | 5.994301 | `metrics_sal.mae_trieu` |
| ext | RMSE (tr) | 8.823457 | 9.796845 | `metrics_sal.rmse_trieu` |
| ext | MAPE | 0.285114 | 0.295557 | `metrics_sal.mape` |
| ext | R² log | 0.380078 | 0.092914 | `metrics_sal.r2_log` |
| ext | R² raw | 0.270998 | 0.101310 | `metrics_sal.r2_raw` |
| ext | within 10 % | 0.237113 | 0.193654 | `metrics_sal.within_10pct` |
| ext | within 20 % | 0.459499 | 0.382237 | `metrics_sal.within_20pct` |
| ext | within 3 tr | 0.471772 | 0.420020 | `metrics_sal.within_3_trieu` |
| ext | Spearman ρ | 0.668079 | 0.645619 | `metrics_sal.spearman` |

- Files: R2 → [A/dl-mtl-caf-rnn-b01-cw-s42-v2/metrics.json](artifacts/dl-mtl-caf-rnn-b01-cw-s42-v2/metrics.json), [metrics_test.json](artifacts/dl-mtl-caf-rnn-b01-cw-s42-v2/metrics_test.json), [external_37k/metrics.json](artifacts/dl-mtl-caf-rnn-b01-cw-s42-v2/external_37k/metrics.json). R3 → [A/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/metrics.json](artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/metrics.json), [metrics_test.json](artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/metrics_test.json), [external_37k/metrics.json](artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/external_37k/metrics.json).
- Test set sizes differ for salary. In v2, 6,773 of the 9,541 test rows disclose a salary. In v3 every row discloses one (6,056) — `metrics_test.json` → `metrics_sal.n`.
- **`docs/04-results.md` rows.** R2 has only the dev row, line 408: `macroF1=0.6322 · MAE=3.70tr · R2log=0.604`. **No `-test` or `-ext37k` row exists for R2.** R3 has three rows: dev, line 1014 (`macroF1=0.6425 · MAE=3.48tr · R2log=0.667`); ext37k, line 1015 (`strict: macroF1=0.6291 · acc=0.6606 (n=2814) · MAE=5.99tr · RMSE=9.80tr · R2log=0.093 · R2raw=0.101 · ±20%=38.2% · rho=0.646`); test, line 1016 (`macroF1=0.6262 · F1=0.6684 · acc=0.6684 · MAE=3.85tr · RMSE=10.91tr · R2log=0.642 · R2raw=0.323 · ±20%=60.3%`, tagged "test-informed(author 2026-12-02, after ext37k)") — [docs/04-results.md](docs/04-results.md).
- R2's test and ext numbers are also in [A/eval_mtl_results_summary-vast-dot20-caf.json](artifacts/eval_mtl_results_summary-vast-dot20-caf.json): test_f1 0.627821, test_acc 0.668169, test_mae 3.923431, test_rmse 10.022652, test_r2_log 0.603031, ext_f1 0.609047, ext_mae 5.214664, ext_rmse 8.823457, ext_spearman 0.668079. They match `metrics_test.json` and `external_37k/metrics.json`.
- **Workbook** `data/eda_xlsx/ket_qua_chay.xlsx`, sheet `00_Runs`: row 862 = `dl-mtl-cafebert-rnn-sal17chunk-h256-s42-ext37k` (n 6114) and row 863 = `…-h256-s42-test` (n 6056). A substring search found no row containing `caf-rnn-b01-cw-s42-v2`, and no R3 dev row.
- **Extra test-split scores for R2 (v2 only).** Rescored on 2026-11-22 (vast dot-24), gate passed. Clean part = near-duplicates of train (Jaccard ≥ 0.9) removed: n_cat 8,452, f1_macro 0.648808; n_sal 5,965, MAE 4.109221. Near-dup part: n_cat 1,089, f1_macro 0.451144; n_sal 808, MAE 2.551861. `clean_train_dev`: n_cat 8,229, f1_macro 0.651077, MAE 4.116218 — [A/dl-mtl-caf-rnn-b01-cw-s42-v2/metrics_test_clean.json](artifacts/dl-mtl-caf-rnn-b01-cw-s42-v2/metrics_test_clean.json); [vast/dot-24-cham-test-sach.md](vast/dot-24-cham-test-sach.md). Dev counterpart: clean 3,369 rows, F1 0.650586, MAE 3.774482; near_dup 443 rows, F1 0.459621 — [metrics_dev_clean.json](artifacts/dl-mtl-caf-rnn-b01-cw-s42-v2/metrics_dev_clean.json). No equivalent file exists for R3.
- Ext bias diagnostics for R3 (from T30 log, not a metrics file): mean error −4.417 tr, median predicted/true 0.799. With the 8 extra fields removed on dev, R3's MAE rose from 3.480 to 5.046, R² log fell from 0.667 to 0.234, and F1 fell from 0.6425 to 0.6234 — [tasks/T30-mtl-rnn-h256.md](tasks/T30-mtl-rnn-h256.md) log 2026-12-02 (logs `logs/t30-ext.txt`, `logs/t30-dev3cot-h256.txt`).

### Inferences
- ext37k contains only 3 text fields. R3 was trained with 11, so it sees fewer fields on ext than in training. T30's dev test without the 8 fields reproduces most of the ext salary drop (dev MAE 3.48 → 5.05 vs ext MAE 5.99). This points to the missing fields, more than the data cleaning, as the main cause of R3's worse ext salary numbers. The author's notes say the cause is "chưa được kiểm" (docs/10 §4.1), so treat this as a lead, not a finding.
- The ext classification gain (+0.020 macro-F1 on nearly the same rows) is the only cross-split comparison on a shared set. Q4 gives its size on a paired 1,000-row sample.

### Gaps
- R2's test and ext numbers have no `04-results.md` row and no workbook row. Their only sources are the JSON files.
- Neither run has per-class or confusion files for test or ext. Per-class numbers below are computed.

## Q3. Is the ext set identical for both runs?

### Takeaway
Almost, but not exactly. Same file, same crosswalk, same 3 masked columns. The difference is de-duplication: it removes ext rows that repost one of *our* postings, checked against the active split directory. v2's corpus is larger (47,707 rows) than v3's (30,279 rows), so v2 removed 50 rows and v3 removed 47. R3's ext set is R2's set plus 3 rows (2 of them strict-labelled). Salary was scored on ext for both runs, on silver labels.

### Cited Findings
- Both scripts read `data/external/vietjobs37k/ext37k-sal.csv`, dedup with `X.overlap_mask(full, X.OurIndex())`, apply `X.load_crosswalk()`, and use `job_title_masked`, `description_masked`, `requirements_masked`. R2 was scored by [scripts/eval_mtl_all.py](scripts/eval_mtl_all.py) lines 43–54 (via `scripts/vast_score_mtl_rnn.sh`). R3 was scored by [scripts/t30_ext37k.py](scripts/t30_ext37k.py), which uses `ext37k()` from [scripts/score_t23_mtl_rnn.py](scripts/score_t23_mtl_rnn.py) lines 79–88 under `VIETJOBS_SPLITS=splits-sal17-11c`.
- `OurIndex` defaults to `out_dir=C.SPLIT_DIR` and reads train/dev/test texts — [src/vietjobs/external.py](src/vietjobs/external.py) lines 173–187. So the dedup reference depends on the split.
- *(computed)* Rebuilt both ext sets read-only with the same code path. File: 6,161 rows. v2: 50 overlapping rows removed → 6,111 rows, 2,812 strict. v3: 47 removed → 6,114 rows, 2,814 strict. Every v2 row is in v3. v3-only rows (file row index / id / title / strict target / salary): 2364 / 14367 / "Trưởng Phòng Công Nghệ" / CNTT / 32.5; 4479 / 27081 / "Nhân Viên Phụ Kho" / none / 7.0; 5433 / 3034 / "Chuyên Viên Kinh Doanh (Kênh MT, Lĩnh Vực Mỹ Phẩm)" / kinh doanh / 15.0.
- *(computed)* R3 on R2's exact 2,812 strict rows: macro-F1 0.6289, accuracy 0.6604. R3 on R2's 6,111 salary rows: MAE 5.9948. Practically unchanged from R3's full-set numbers.
- The `id` column of ext37k-sal.csv is **not unique**: 5,817 distinct ids across 6,111 rows. Use (`id`, `job_title`, salary) or the file row order as the key.
- Crosswalk 60 → 16 is still a draft: "draft 2026-09-17, chưa duyệt" in the Prep column of 04-results lines 1015 etc. Docs/10 §4.1 says "bảng ánh xạ 60 → 16 vẫn chưa duyệt". The salary label is silver (precision 97.0 %) — [docs/10-danh-gia-ngoai.md](docs/10-danh-gia-ngoai.md) §4.1.
- Category on ext is scored strict only: single-label rows where `strict_target` is not null. 2,812 / 2,814 rows — `metrics_cat_strict.n`.

### Inferences
- The 3-row difference does not change the conclusions: R3 numbers on R2's rows match R3's full numbers to 3–4 decimals.

### Gaps
- docs/10 §4.1 describes only the v3 ext setup (6,114). The 6,111-row v2 count appears only in vast logs (dot-16, dot-17) and R2's metrics file.

## Q4. Per-class F1: which classes moved most?

### Takeaway
On **dev** (different rows per split), the biggest gains were nông nghiệp (+0.079), du lịch (+0.067), xây dựng (+0.053) and tài chính (+0.051). The biggest losses were nhóm nghề khác (−0.082), CNTT (−0.069) and y tế (−0.045). On a **paired ext sample** (the same 1,000 rows, both models), the biggest gains were kỹ thuật điện (+0.216), nhóm nghề khác (+0.190), xây dựng (+0.090) and logistics (+0.076). The biggest losses were ngôn ngữ (−0.111), y tế (−0.111), giáo dục (−0.089) and du lịch (−0.068). Classes in the sample are small (5–186 rows), so single-class moves are noisy. **Per-class test F1 was not computed** (see Gaps).

### Cited Findings
*(computed)* Dev per-class F1 from `predictions_dev.parquet` (`y_true_cat`, `y_pred_cat`) of each run. Unweighted means reproduce the logged macro-F1 0.6322 / 0.6425.

| Class | n dev v2 | F1 R2 | n dev v3 | F1 R3 | Δ |
|---|---|---|---|---|---|
| nhóm_nghề_khác | 25 | 0.2400 | 14 | 0.1579 | −0.0821 |
| công_nghệ_thông_tin_kỹ_thuật_số | 219 | 0.7532 | 111 | 0.6847 | −0.0686 |
| y_tế_dược_chăm_sóc_sức_khỏe_công_nghệ_sinh_học | 47 | 0.5786 | 33 | 0.5333 | −0.0453 |
| kỹ_thuật_điện_điện_tử_viễn_thông | 103 | 0.5285 | 67 | 0.5091 | −0.0194 |
| kinh_doanh_bán_hàng_chăm_sóc_khách_hàng | 786 | 0.5787 | 470 | 0.5697 | −0.0090 |
| marketing_truyền_thông_quảng_cáo_nội_dung | 402 | 0.8040 | 284 | 0.8058 | +0.0017 |
| sản_xuất_lao_động_phổ_thông_cơ_khí | 417 | 0.6493 | 257 | 0.6523 | +0.0030 |
| giáo_dục_đào_tạo_nghiên_cứu | 131 | 0.7077 | 81 | 0.7174 | +0.0097 |
| nhân_sự_hành_chính_pháp_chế_tư_vấn | 233 | 0.7215 | 145 | 0.7331 | +0.0116 |
| ngôn_ngữ_dịch_thuật | 32 | 0.7013 | 19 | 0.7317 | +0.0304 |
| thiết_kế_nghệ_thuật_giải_trí_truyền_hình_báo_chí | 268 | 0.4965 | 162 | 0.5379 | +0.0414 |
| logistics_vận_tải_chuỗi_cung_ứng | 155 | 0.7640 | 100 | 0.8056 | +0.0416 |
| tài_chính_kế_toán_ngân_hàng_bảo_hiểm | 373 | 0.8517 | 261 | 0.9029 | +0.0511 |
| xây_dựng_kiến_trúc_bất_động_sản | 141 | 0.5523 | 100 | 0.6054 | +0.0531 |
| du_lịch_nhà_hàng_khách_sạn_dịch_vụ | 443 | 0.5693 | 299 | 0.6360 | +0.0667 |
| nông_nghiệp_năng_lượng_môi_trường | 37 | 0.6190 | 19 | 0.6977 | +0.0786 |

*(computed)* Ext strict per-class F1. The paired sample is R2's `external_37k/sample1k/predictions.parquet`: 1,000 strict rows drawn with seed 20260826 by `scripts/analyze_ext37k_1k.py`. All 1,000 were matched to R3's `external_37k/predictions.parquet` on (id, job_title, salary), and all 1,000 targets agree. "F1 R3 full" is R3 on all 2,814 strict rows; R2 has no full-set ext predictions.

| Class | n (1k) | F1 R2 (1k) | F1 R3 (1k) | Δ (1k) | n full | F1 R3 full |
|---|---|---|---|---|---|---|
| ngôn_ngữ_dịch_thuật | 10 | 0.8889 | 0.7778 | −0.1111 | 20 | 0.7273 |
| y_tế_dược_… | 11 | 0.8800 | 0.7692 | −0.1108 | 42 | 0.8387 |
| giáo_dục_đào_tạo_nghiên_cứu | 34 | 0.5664 | 0.4776 | −0.0888 | 102 | 0.4947 |
| du_lịch_nhà_hàng_khách_sạn_dịch_vụ | 33 | 0.6849 | 0.6173 | −0.0676 | 76 | 0.4706 |
| công_nghệ_thông_tin_kỹ_thuật_số | 37 | 0.8485 | 0.8485 | 0.0000 | 94 | 0.8555 |
| nhân_sự_hành_chính_pháp_chế_tư_vấn | 186 | 0.4719 | 0.4733 | +0.0014 | 529 | 0.5000 |
| thiết_kế_nghệ_thuật_… | 63 | 0.6383 | 0.6400 | +0.0017 | 154 | 0.6614 |
| marketing_truyền_thông_… | 83 | 0.8488 | 0.8555 | +0.0067 | 226 | 0.8812 |
| kinh_doanh_bán_hàng_… | 100 | 0.5888 | 0.5969 | +0.0081 | 291 | 0.6268 |
| tài_chính_kế_toán_… | 167 | 0.9302 | 0.9422 | +0.0120 | 477 | 0.9283 |
| sản_xuất_lao_động_phổ_thông_cơ_khí | 93 | 0.4977 | 0.5192 | +0.0215 | 267 | 0.5296 |
| logistics_vận_tải_chuỗi_cung_ứng | 106 | 0.5263 | 0.6024 | +0.0761 | 299 | 0.6366 |
| nông_nghiệp_năng_lượng_môi_trường | 5 | 0.5882 | 0.6667 | +0.0784 | 21 | 0.6000 |
| xây_dựng_kiến_trúc_bất_động_sản | 38 | 0.4270 | 0.5170 | +0.0900 | 131 | 0.5412 |
| nhóm_nghề_khác | 10 | 0.1176 | 0.3077 | +0.1900 | 19 | 0.2222 |
| kỹ_thuật_điện_điện_tử_viễn_thông | 24 | 0.3030 | 0.5185 | +0.2155 | 66 | 0.5507 |

- *(computed)* On the paired 1,000 rows: macro-F1 R2 0.6129 (matches `sample1k/metrics.json` → `ext_cat.f1_macro` = 0.612914), R3 0.6331. Accuracy R2 0.636, R3 0.653. Discordant pairs: R2 right / R3 wrong = 53, R2 wrong / R3 right = 70. Salary MAE on the same 1,000 rows: R2 5.5715 (matches `ext_sal.mae_trieu` = 5.571463), R3 6.3602.

### Inferences
- With 53 vs 70 discordant pairs, an exact McNemar test would likely not be significant at α = 0.05. This is my estimate; I did not run the test. A two-sided exact binomial with n = 123 needs roughly ≤ 50 in the smaller cell.
- Dev per-class deltas mix model and data-set changes (different rows, different label cleaning). They are not paired.

### Gaps
- **Per-class test F1 not computed.** R3 has no saved test predictions. R2's `predictions_test.parquet` has predictions only (no labels), so labels would have to be read from `data/processed/splits/test.csv`. I did not read test labels, to respect AGENTS.md Rule 5 (test read once, for reporting). The author should decide whether to allow it. Even then, v2 and v3 test sets are different rows, so test per-class comparisons cannot be paired.
- No per-class file exists for R2 on the full 2,812-row ext set.

## Q5. Saved per-row predictions (for paired tests)

### Takeaway
Paired comparison is possible only on the **ext 1,000-row sample** (both runs). Unpaired per-class work is possible on each run's own dev. A full-ext pairing needs R2 re-scored on ext with predictions saved. Test cannot be paired: R3 has no test predictions, and the two test sets differ.

### Cited Findings
| File | Rows | Columns | Run |
|---|---|---|---|
| [A/dl-mtl-caf-rnn-b01-cw-s42-v2/predictions_dev.parquet](artifacts/dl-mtl-caf-rnn-b01-cw-s42-v2/predictions_dev.parquet) | 3,812 | y_true_cat, y_pred_cat, y_true_sal, y_pred_sal, proba_cat | R2 dev |
| [A/dl-mtl-caf-rnn-b01-cw-s42-v2/predictions_test.parquet](artifacts/dl-mtl-caf-rnn-b01-cw-s42-v2/predictions_test.parquet) | 9,541 | pred_cat, pred_log (no labels, no id; row order of `splits/test.csv` per dot-24) | R2 test |
| [A/dl-mtl-caf-rnn-b01-cw-s42-v2/external_37k/sample1k/predictions.parquet](artifacts/dl-mtl-caf-rnn-b01-cw-s42-v2/external_37k/sample1k/predictions.parquet) | 1,000 | id, job_title, strict_target, y_pred_cat, y_true_sal, y_pred_sal | R2 ext sample |
| R2 full ext predictions | — | **do not exist** (only `external_37k/metrics.json`) | — |
| [A/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/predictions_dev.parquet](artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/predictions_dev.parquet) | 2,422 | y_true_cat, y_pred_cat, y_true_sal, y_pred_sal, proba_cat | R3 dev |
| R3 test predictions | — | **do not exist** (only `metrics_test.json`; `scripts/t30_test.py` did not save them) | — |
| [A/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/external_37k/predictions.parquet](artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/external_37k/predictions.parquet) | 6,114 | y_true, y_pred (salary, tr), strict_target, pred_cat — **no id column**; row order = `ext37k()` output under `VIETJOBS_SPLITS=splits-sal17-11c` (verified in this session: strict_target and y_true match the rebuilt order row by row) | R3 ext full |

- The R3 ext file has no id. To join it to R2's sample, rebuild the v3 ext order (`score_t23_mtl_rnn.ext37k()` with `VIETJOBS_SPLITS=splits-sal17-11c`) and take `id`/`job_title` from it. `id` alone is not unique.

### Inferences
- For a full-ext paired McNemar / bootstrap, re-score R2 on ext with predictions saved, from its existing `best.pt` and `best_sal.pt`. Ext is not `test`, so Rule 5 does not block this. It needs the CafeBERT encoder (GPU or slow CPU).

### Gaps
- Overlap between the v2 and v3 test sets (how many v3 test rows were in v2 train) was not measured. That would require reading both test files.
