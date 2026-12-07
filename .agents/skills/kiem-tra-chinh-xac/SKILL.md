---
name: kiem-tra-chinh-xac
description: "Check the factual accuracy of one thesis chapter against the code and the run artifacts — every hyper-parameter, architecture detail, preprocessing step, data count and result number is traced to the line of code, config.json, metrics.json, EDA json or sal17 row in 04-results.md that proves it — and return a claim-by-claim table of matches, mismatches and claims with no source. Use this skill when the user asks whether the report matches the code, to verify or fact-check a chapter, invokes /kiem-tra-chinh-xac, or before a chapter is written into the Doc."
trigger: "Use this skill when the user asks whether the report matches the code, to verify or fact-check a chapter, invokes /kiem-tra-chinh-xac, or before a chapter is written into the Doc."
version: 1
---

# Kiểm tra độ chính xác — report against code

`kiem-tra-van` checks how a chapter is written. This skill checks whether what it
says is **true**: the report must describe the code that actually ran and the numbers
that run actually produced. Read-only — it never edits the chapter or the code.

## Input

One chapter: the thesis Google Doc (`18Dee72OQjqRkTHYu-vMBZmSZ1FKdpAOzrM3lQlo3pTw`,
export `text/plain`) cut to that chapter, or a local draft (`tasks/T29-nhap-chuong-*.md`).

## Step 1 — extract the claims

List every checkable statement, one per row. A claim is anything that could be
wrong: a number, a hyper-parameter, a layer, an order of steps, a column list, a
count, a "the model does X", a cross-reference to a result. Skip pure definitions
of textbook concepts unless they state how *this* project applies them.

## Step 2 — find the source for each claim

Scope is split scheme v3 only (`data/processed/splits-sal17-11c`, run ids with `sal17`).
The final model is `dl-mtl-cafebert-rnn-sal17chunk-h256-s42`.

| Kind of claim | Where the truth lives |
|---|---|
| Final model hyper-parameters (lr, dropout, hidden, α, β, class weight, label smoothing, last4, chunked, patience, epochs) | `artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/config.json`, then the code that reads each key |
| Final model results, best epoch | `artifacts/<run_id>/metrics.json`, `metrics_test.json`, `history.jsonl`; the `sal17` row in `docs/04-results.md` |
| Other v3 runs (encoder comparison, Dense, single-task, T24 losses, truncation vs chunking) | `artifacts/<run_id>/config.json` + `metrics.json`; rows in `04-results.md` |
| Dense / RNN head layers and their order | `src/vietjobs/dl/heads.py` |
| Loss functions and their formulas, weights, defaults | `src/vietjobs/dl/train_dl.py` (`NoisyLabelLoss`, `compute_salary_bin_weights`), `dl/heads.py` (`class_weights`), `dl/focal_loss.py`, `dl/train_mtl.py` |
| Soft labels, oversampling, other training extras | `src/vietjobs/dl/extra.py` |
| Encoders, max length, pooling, last-4 layers, chunking | `src/vietjobs/dl/encode.py` |
| Which columns are read, field join, leak masking | `src/vietjobs/dl/text.py`, `features.py` (`resolve_column`), `tests/test_no_leak.py` |
| Vietnamese preprocessing steps and their order | `src/vietjobs/vitext.py`, `dl/text.py` |
| Cleaning, de-duplication, label repair, split sizes, seed | `src/vietjobs/dataset.py`, `config.py`, `data/processed/splits-sal17-11c/manifest.json` |
| Data measurements on v3 | `artifacts/eda/ch3-v3.json`, `ch1-v3.json`, `floors-sal17-11c.json`, `token_lengths-sal17-11c.json` |
| External evaluation | `src/vietjobs/external.py`; `<run_id>-ext37k` rows in `04-results.md` |
| References `[n]` | the Doc's TÀI LIỆU THAM KHẢO and `docs/bao-cao/08-tai-lieu-tham-khao.md` |

Read the actual code path the run used, not a default: a CLI default in
`train_dl.py` can differ from what `config.json` shows was passed (e.g. `cw_beta`
default 0.9999 vs 0.999 in the final run). The run's config wins.

## Step 3 — verdict per claim

- **Khớp** — the source says the same thing. Cite `file:line` or `run_id/key`.
- **Sai** — the source says something else. Give both values.
- **Không thuộc v3** — true, but only for a run on an older split.
- **Không có nguồn** — nothing in the repository proves it.

Also flag the same quantity written with two different values anywhere in the Doc.

## Output

A one-line verdict (n claims: x khớp, y sai, z không thuộc v3, w không có nguồn), then a
table in Vietnamese:

| # | Mục | Nội dung báo cáo | Nguồn | Kết luận | Sửa thành |

List every claim, not only the wrong ones, so the author can see what was checked.
Do not fix the chapter unless the user asks; when asked, fix the draft and run
`kiem-tra-van` afterwards.
