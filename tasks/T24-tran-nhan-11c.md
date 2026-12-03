# T24 — label-noise ceiling and error sources on `splits-sal17-11c`

**Goal.** The author's target is `category` macro-F1 0.70 (R² log 0.65 is already met on dev by the
salary RNNs). The three RNNs stall at 0.633–0.641 on dev. Measure whether the data allows 0.70 and
where the errors come from, before choosing between relabelling, merging classes or fine-tuning.
Opened 2026-11-26 at the author's request. Reads `train` and `dev` only; `test` not read.

## Measurements (2026-11-26, Mac, `.venv`)

Keys are the text the model reads (`dl/text.build_text`), not `group_id` (author: do not rely on it).
Oracle = predict the majority label of rows sharing the key; scored on the same `train` rows.

| Key (train, 21,801 rows) | Oracle acc | Oracle macro-F1 |
|---|---|---|
| 3 base columns (`category` family: title, description, requirements) | 0.8079 | **0.8133** |
| 3 base + `province` / `location_raw` / `contract_type` / `experience_raw` | 0.8088–0.8172 | 0.8140–0.8226 |
| 3 base + `benefits_text` | 0.9288 | 0.9274 |
| 11 columns (`salary` family, what the RNN reads) | 0.9745 | 0.9742 |

- 3-column groups: 4,342 with several rows, 3,665 of them with several labels (8,316 rows).
- Fields that describe the job add ≤ 0.01 to the ceiling. `benefits_text` and the 11-column string
  separate most reposts because they are nearly unique per posting, not because they name the
  occupation. Working ceiling: **≈ 0.81 macro-F1**, against 0.6406 for the best RNN.
- `dev` cannot be measured this way: 2 dev rows share their 11-column text with `train`, 3 dev texts repeat.
  The ceiling assumes `dev` carries the same noise as `train` (same random split).

**Per-class F1, dev (2,422 rows), RNN `-rnn-sal17chunk-s42`.** Lowest: `nhóm_nghề_khác` 0.143 / 0.240
/ 0.273 (PhoBERT / CafeBERT / BamiBERT, 14 rows); `kỹ_thuật_điện…` 0.50–0.52 (67); `thiết_kế…`
0.49–0.52 (162); `kinh_doanh…` 0.55–0.60 (470). Highest: `tài_chính…` 0.90–0.91 (261). 539 dev rows are
wrong in all three RNNs; CafeBERT is wrong on 794.

**Two indicators on the same class pairs.**

| Pair | CafeBERT RNN errors on dev | Train 3-column groups holding both labels |
|---|---|---|
| du_lịch ↔ kinh_doanh | 74 + 36 (top pair) | 414 (top pair) |
| du_lịch → sản_xuất | 28 | 304 |
| marketing ↔ thiết_kế | 29 (marketing → thiết_kế) | 294 |
| sản_xuất ↔ kinh_doanh | 27 + 22 | 281 |
| thiết_kế → xây_dựng | 42 | 240 |

A6 (class-centroid cosine, CafeBERT pooled chunked `last4` train vectors, mean-centred): highest
công_nghệ–marketing 0.648, du_lịch–kinh_doanh 0.643; none above 0.80. Raw cosines are all ≈ 1.0
(a shared component dominates), so only the centred numbers are read.

**Reading.** The classes are separable in the vectors; the labels on them are not consistent. The
main limit is label inconsistency on five class pairs, not the encoder. Caveats: RNN is one seed;
`dev` is small; the ceiling is measured on `train`.

## Tasks

| ID | What | Status | Owner | Evidence |
|---|---|---|---|---|
| T24.1 | Measure the ceiling, per-class F1, top confusions, A6 | done | Claude | this sheet |
| T24.2 | Choose a model-side next step (author, 2026-11-26: **no relabelling, no data change** — only algorithm, training method, architecture) | done: test on Dense first, then RNN | author | — |
| T24.3 | CafeBERT Dense `category`, chunked, 5 seeds, on rental 29: `base` (T23 config rerun on the same machine), `soft` (`--soft-labels`), `sce`, `gce` (paper defaults, not tuned). Rule fixed before reading: a variant counts only if it beats `base` by ≥ 0.01 mean dev macro-F1 over 5 seeds | done — no variant passes | Claude | `scripts/vast_run_t24.sh`; run_ids `dl-cat-cafebert-dense-sal17chunk-t24{base,soft,sce,gce}-s{42..46}` |
| T24.4 | Post-hoc logit adjustment, τ = 1 fixed, on `t24base` dev probabilities | done — fails | Claude | T24.3 |
| T24.5 | Winners of T24.3–T24.4 on one RNN run each | dropped (no winner) | Claude | T24.3 |

## T24.3–T24.4 results (dev, 2,422 rows, CafeBERT Dense chunked, 5 seeds, rental 29, `cpu`)

| Variant | macro-F1 mean ± sd | Δ vs base (paired) | Seeds better |
|---|---|---|---|
| base (T23 config) | 0.6296 ± 0.0023 | — | — |
| soft (`--soft-labels`) | 0.6300 ± 0.0029 | +0.0004 ± 0.0017 | 4/5 |
| sce | 0.6233 ± 0.0044 | −0.0062 ± 0.0046 | 1/5 |
| gce | 0.6226 ± 0.0059 | −0.0069 ± 0.0070 | 1/5 |
| base + logit adjustment τ = 1 | 0.4532 ± 0.0015 | −0.1764 ± 0.0013 | 0/5 |

`base` on rental 29 equals the desktop runs seed by seed (seed 42: 0.6304 on both; mean 0.6296 on both), so Dense on `cpu` is machine-independent here.
No variant reaches the +0.01 rule. Soft targets are neutral. SCE and GCE lose macro-F1 but raise accuracy
(gce micro-F1 0.669–0.673 vs base 0.659–0.667): they favour large classes, the under-fitting risk on small
classes noted by the research. Logit adjustment collapses because the model is already trained with
class weights: the prior is corrected twice.
Source: `artifacts/dl-cat-cafebert-dense-sal17chunk-t24*-s4{2..6}/metrics.json`, `predictions_dev.parquet`; rows `*-t24*` in `docs/04-results.md`.

## Log

| Date | Who | What |
|---|---|---|
| 2026-11-26 | Claude | T24.1 measured; RNN `category` artifacts pulled to the Mac (PhoBERT, CafeBERT from the desktop; BamiBERT from rental 29) |
| 2026-11-26 | Author | Rule: labels and data stay as they are; improvements come only from algorithm, method and model structure |
| 2026-11-26 | Claude | Ensemble of existing RNN `category` runs on dev (probability average): PhoBERT+BamiBERT 0.6515, all three 0.6469, best single 0.6406 — chosen on dev, so optimistic. Deep-research weaknesses noted: soft targets mainly help calibration; GCE/SCE can underfit; logit adjustment targets balanced error, not macro-F1, and double-counts the prior with class weights; dev selection is optimistic. Code: `--soft-labels`, `--loss sce|gce` (`tests/test_t24_noisy.py`). T24.3 started on rental 29 |
| 2026-11-26 | Claude | T24.3–T24.4 done on rental 29 (10:10–10:56 UTC): no variant passes; T24.5 dropped. 20 rows appended to `04-results.md`, workbook regenerated |
| 2026-12-03 | Claude | T24.4 made reproducible: `scripts/t24_logit_adjust.py` (π = `train` class share, τ = 1) → `artifacts/eda/t24-logit-adjust.json`; reproduces 0.4532 ± 0.0015, Δ −0.1764 ± 0.0013 over seeds 42–46 |
| 2026-12-03 | Claude | T24.1 ceiling made reproducible: `scripts/t24_ceiling.py` → `artifacts/eda/t24-ceiling.json`; segmented key gives acc 0.8079, macro-F1 0.8133 (ties broken alphabetically, `mode()`, as dataset-diagnosis A3). Tie-break matters: most-frequent-first ordering gives 0.8092 |
| 2026-12-03 | Author | Noise-handling variants are not re-run on the final model (`dl-mtl-cafebert-rnn-sal17chunk-h256-s42`, MTL RNN). Same data as T24.3 (v3, CafeBERT 512 chunked, same 2,422 `dev` rows and labels), only the body differs; T24.5 stays dropped and the thesis says the test was on Dense |
| 2026-12-03 | Claude | Error-source check on the final model's dev predictions: `scripts/t24_semantic_check.py` → `artifacts/eda/t24-semantic.json`. 781 errors; when wrong the true label is the 2nd choice in 57–67 %; dev rows with a near-identical (TF-IDF cos ≥ 0.9) train text err 0.52 vs ≈ 0.28 otherwise; 616 / 781 errors have no near-identical train text → mostly semantic class overlap. Literature review in `reports/Nhãn mâu thuẫn tin đăng lại.md`; thesis prompt `tasks/T24-prompt-bao-cao.md` updated |
