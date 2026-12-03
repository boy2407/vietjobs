---
name: soi-lap-luan
description: "Find weak reasoning in one thesis chapter (the Google Doc report or a draft under tasks/ or docs/bao-cao/) — conclusions stronger than the evidence, 'because A so B' with no measurement linking A and B, and contradictions with other chapters — verify each against the run artifacts, and return a table of weak points with a fix for each. Use this skill when the user asks to find weak arguments, stress-test or defend a chapter, asks what the committee could attack, or invokes /soi-lap-luan."
trigger: "Use this skill when the user asks to find weak arguments, stress-test or defend a chapter, asks what the committee could attack, or invokes /soi-lap-luan."
version: 1
---

# Soi lập luận — one chapter at a time

`kiem-tra-van` checks the prose and `kiem-tra-chinh-xac` checks each number against
the code. This skill checks the **reasoning**: does each claim follow from what was
measured? It reads one chapter, lists the weak points, and does not rewrite the
chapter unless the user asks.

## Input

- A chapter of the thesis Google Doc (`18Dee72OQjqRkTHYu-vMBZmSZ1FKdpAOzrM3lQlo3pTw`),
  exported as text (Drive connector `download_file_content`, `text/plain`, or `gws`), or
- a local draft (`tasks/T29-nhap-chuong-*.md`, `tasks/*-prompt-*.md`, `docs/bao-cao/*.md`).

Also read the MỤC LỤC and the other chapters, **only to compare** (group C). Read
`GLOSSARY.md` for the fixed meaning of terms.

## What to look for

**A. Conclusion stronger than the evidence.**
- A gap below 0.005 macro-F1 (the comparison rule in 4.1) or inside the seed band
  (`tasks/T24-tran-nhan-11c.md`, T8.12/T8.13 in `TASKS.md`) called "better" or "worse".
- One seed, or selected and reported on the same `dev`, written as a settled result.
- A result measured on another configuration (e.g. Dense) stated for the final model.
- An approximate ceiling (majority-label rule) called an upper bound.
- A number measured on `train` stated for `dev` or `test` without the assumption.
- A proxy named as the thing itself (TF-IDF overlap called "semantic"; error counts
  called "noise").
- A claim generalised beyond split v3 or beyond this dataset.

**B. Missing causal link.**
- "vì / do / nên / dẫn đến / cho thấy" with no measurement connecting the two sides.
- A model choice whose stated reason does not follow the selection rule the thesis
  set (ch.4 "Lý do chọn").
- A negative result explained by a hypothesis that was not measured, written as if it
  was.

**C. Contradiction across chapters.**
- The same quantity with different values or scopes in two places.
- An objective in ch.1 §1.6 with no matching result; a theory in ch.2 never used;
  a method in ch.3/4 with no theory in ch.2.
- A term used against its `GLOSSARY.md` meaning.

## Verify before reporting

Each weak point must be checked against a source — `docs/04-results.md`,
`artifacts/<run_id>/metrics.json`, `artifacts/eda/*.json`, `tasks/*.md`, `TASKS.md`.
Report only what the sources confirm is weak. If a claim might be fine but you
cannot find its evidence, report it as "chưa có nguồn", not as wrong.

## Output

One verdict line, then a table in Vietnamese:

`Mục | Câu trích (ngắn) | Nhóm A/B/C | Vì sao yếu (số + nguồn) | Cách vá`

The fix is one of: add a measurement (name the task), soften the sentence (give the
replacement sentence), state the limitation (give the sentence), or drop the
sentence. Order by section. Then list what only the author can decide.

Out of scope: style, number format, icons (→ `kiem-tra-van`); each parameter against
the code (→ `kiem-tra-chinh-xac`). After the user applies fixes, run `kiem-tra-van`.
