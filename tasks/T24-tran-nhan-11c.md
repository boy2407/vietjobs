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
| T24.2 | Choose a model-side next step (author, 2026-11-26: **no relabelling, no data change** — only algorithm, training method, architecture) | todo | author | — |

## Log

| Date | Who | What |
|---|---|---|
| 2026-11-26 | Claude | T24.1 measured; RNN `category` artifacts pulled to the Mac (PhoBERT, CafeBERT from the desktop; BamiBERT from rental 29) |
| 2026-11-26 | Author | Rule: labels and data stay as they are; improvements come only from algorithm, method and model structure |
