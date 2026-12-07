---
name: kiem-tra-van
description: "Check the prose of one thesis chapter (the Google Doc report or a draft under tasks/ or docs/bao-cao/) against the author's writing rules — author's voice, plain and easy to follow, no icons, only work that was done, split scheme v3 only, every number sourced, Vietnamese number format, correct cross-references — and return a numbered list of fixes. Use this skill when the user asks to check, review or proofread a chapter of the report, invokes /kiem-tra-van, or after drafting or rewriting a chapter before it goes into the Doc."
trigger: "Use this skill when the user asks to check, review or proofread a chapter of the report, invokes /kiem-tra-van, or after drafting or rewriting a chapter before it goes into the Doc."
version: 1
---

# Kiểm tra văn — one chapter at a time

The report is the author's graduation thesis, read by the supervisor. This skill
reads **one chapter** and lists what to fix. It does not rewrite the chapter unless
the user asks; the author reviews each chapter before the next one.

## Input

- A chapter of the thesis Google Doc (`18Dee72OQjqRkTHYu-vMBZmSZ1FKdpAOzrM3lQlo3pTw`),
  exported as text (Drive connector `download_file_content`, `text/plain`, or `gws`), or
- a local draft (`tasks/T29-nhap-chuong-*.md`, `docs/bao-cao/*.md`).

Cut the text to the one chapter asked for (from its `N. TITLE` line to the next
chapter's). Also read the MỤC LỤC in the Doc — it is the author's approved outline.

## The rules, in the order they are checked

1. **Outline.** Headings and their order match the MỤC LỤC exactly. Every heading
   in the MỤC LỤC has a body; no section exists in the body that is not in it.
2. **Only what was done.** Every method, model, loss, step or measurement described
   was actually run. Verify against `docs/04-results.md`, `TASKS.md`, `tasks/*.md`,
   and the code under `src/vietjobs/`. Remove: alternatives that were not used
   ("một lựa chọn khác là…"), approaches discussed only to be rejected, plans
   ("sẽ", "dự kiến", "đề xuất"), and anything from the closed classical track
   (AGENTS.md Rule 12).
3. **Split scheme v3 only.** The report is written on `data/processed/splits-sal17-11c`
   (run ids containing `sal17`). A result, run or experiment that exists only on an
   older split is not described. No comparison with other split versions unless the
   author asks for it. Check each experiment named in the chapter has `sal17` rows
   in `04-results.md`. The final model is `dl-mtl-cafebert-rnn-sal17chunk-h256-s42`
   (multi-task, RNN body, CafeBERT); every "mô hình chốt" sentence must match its
   `config.json` and `metrics.json`.
4. **No icons.** No emoji or symbol markers in the text (`⛔`, `✍️`, `✅`, `⚠️`, `→`
   used as decoration). A missing number or a missing citation is **reported to the
   author in the findings**, not written into the chapter.
5. **Author's voice.** Written as the student describing their own work: "đề tài",
   "khóa luận", passive or neutral voice. Not a lecturer ("ta", "chúng ta hãy",
   "các em"), not a chatbot ("lưu ý rằng", "điều quan trọng là").
6. **Plain and easy to follow.** Each concept goes: what problem it solves → the idea
   in plain words → the definition or formula → how the thesis used it. A term is
   explained the first time it appears. Short sentences, one idea each. Parameters
   are not piled into the middle of a sentence; put them in their own sentence.
   No paragraph restates a table or another section — link to it.
7. **Numbers.** Every number traces to `metrics.json`, `summary.json`,
   `manifest.json`, `artifacts/eda/*.json` or a `sal17` row in `04-results.md`.
   A number that belongs to another chapter (data measurements → Ch. 3, results →
   Ch. 4) is pointed to, not repeated. The same quantity must have the same value
   wherever it appears in the Doc.
8. **Vietnamese format.** Decimal comma, thousands dot (`0,6296`, `30.279`).
   Code identifiers, file names and column names stay as they are.
9. **Citations.** Every `[n]` exists in the reference list and the claim matches
   that paper. A claim that needs a source and has none is listed in the findings.
   Never invent an author, title, venue or year.
10. **Cross-references.** Every "mục x.y", "Chương n", "Bảng", "Hình" and equation
    number points at something that exists with that number in the current MỤC LỤC.
    Equation numbers run (n.1), (n.2)… in order within the chapter.

## Output

A short verdict line, then a numbered list, one finding per line:

`<section> — <rule #> — <what is wrong> — <the fix>`

Group nothing; order by section. Then a separate list of things only the author
can supply (missing citations, numbers not yet measured). Write the findings in
Vietnamese, briefly. If the user asks to apply the fixes, edit the draft, re-run
this check, and only then write to the Doc.
