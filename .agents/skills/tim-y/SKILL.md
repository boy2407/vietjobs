---
name: tim-y
description: "Gather the ideas a thesis chapter or section must contain, before any outline is drawn — for the chosen chapter, collect from the repo what was actually done (runs, code, measurements, decisions), what the MỤC LỤC promises, what the supervisor asked for, and which concepts need explaining, then return a sourced list of ideas with their evidence and the gaps only the author can fill. Use this skill when the user asks to find ideas, gather material, list what to write, or prepare input for the outline (dàn ý) of a chapter or section, or invokes /tim-y."
trigger: "Use this skill when the user asks to find ideas / gather material / list what to write for a chapter or section, wants input for the dàn ý, or invokes /tim-y."
version: 2
---

# Tìm ý — material for the outline of one chapter

This skill produces the **raw ideas** a chapter needs. It does not draw the outline
(dàn ý) and does not write prose; its output is what the outline is built from.
One chapter or section per run.

## Input

- The chapter or section asked for (e.g. "chương 3", "mục 4.6"). If unclear, ask once.
- The approved outline: MỤC LỤC in the thesis Google Doc
  (`18Dee72OQjqRkTHYu-vMBZmSZ1FKdpAOzrM3lQlo3pTw`), `tasks/T25-muc-luc-v3.md` and
  Chương 1 §1.10 (`Cấu trúc khóa luận`). The headings there are fixed; ideas are
  found *for* them, not against them. Read the Doc's current headings, not only the
  repo: the two copies must match (Rule 15). If they disagree, report it and ask
  which wins.

## Where ideas come from (read in this order, only what the chapter needs)

1. **Promise** — the MỤC LỤC entry, the section `Mục tiêu của đề tài` in Chương 1
   (`docs/bao-cao/02-chuong-1-gioi-thieu.md`), and `docs/bao-cao/quy-uoc-viet.md`
   (voice, scope, chosen model, `test` rule).
2. **What was done** — `TASKS.md` (done items), `tasks/*.md` sheets for the topic,
   `docs/04-results.md` (`sal17` rows only), `artifacts/<run_id>/{config,metrics}.json`,
   `artifacts/eda/*.json`, `manifest.json`, and the code under `src/vietjobs/`.
3. **Why it was done that way** — `docs/00`–`09` notes (ablations, decisions, failed
   runs: failures are ideas too, Rule 7 item 4), `vast/` logs for run conditions.
4. **Concepts a reader must meet first** — `docs/nen-tang/`, `tasks/T29-khai-niem-khoa-hoc.md`.
5. **Existing drafts** — `docs/bao-cao/*.md`, `tasks/T29-nhap-*.md`, and the current
   text in the Doc, so ideas are not duplicated across chapters.
6. **Supervisor's asks** — the Weekly Report sheet (tab "Việc cần làm") and memory
   notes on CBHD requests.
7. **Literature** — `docs/bao-cao/08-tai-lieu-tham-khao.md` and `tasks/T6-lit-survey.md`.
   Only papers already read; never invent a source.

## Filters every idea must pass

- **Done only** (Rule 11): no plans, no alternatives not run, no closed classical track (Rule 12).
- **Split scheme v3 only**: evidence is `sal17` runs on `splits-sal17-11c`. Data
  descriptions use the cleaned data (30.279 tin, Rule 8); a number measured before
  filtering is labelled `tệp gốc (47.707 tin)`. No version names (v1, v2, v3,
  "lược đồ") in the idea text; file names and run ids stay as they are.
- **The thesis as settled** (`quy-uoc-viet.md`): two tasks only, occupation and
  salary on salary-disclosed postings (`disclosed` is gone); the chosen model is
  `dl-mtl-cafebert-rnn-sal17chunk-h256-s42` (ADR 0001); `test` carries only the
  chosen model's score; ext37k states a limit, never selects a model.
- **Sourced**: each idea names its file (`metrics.json`, a row in `04-results.md`, a code
  path, a `tasks/` sheet). No source, no idea — it goes to the gaps list.
- **Belongs here**: a number or topic owned by another chapter is a pointer, not an idea.
  Data measurements and the system description → Ch. 3 (§3.4), results → Ch. 4.
  Check the owner against the current MỤC LỤC, not this line.
- **Rule 10's five things** for any run: what was run, what the model is, how data was
  handled, how Vietnamese text was processed, what the analysis said. Check each is covered.

## Output (Vietnamese, brief)

1. **Mục tiêu của chương** — one or two lines: what the reader must understand after it.
2. **Danh sách ý**, grouped by MỤC LỤC heading. One line each:
   `<ý> — <nguồn> — <bằng chứng/số đã đo> — <vì sao đưa vào>`
   Mark each as: `bắt buộc` (the heading is empty without it), `nên có`, or `có thể bỏ`.
3. **Khái niệm cần giải thích trước** — terms first used here, in the order met
   (problem solved → idea → how the thesis used it).
4. **Thất bại / kết quả âm cần giữ** — runs or ablations that did not help but were done.
5. **Chỗ trống chỉ tác giả điền được** — missing numbers, missing citations, decisions
   not recorded anywhere. Reported here, never written into the chapter as a marker.
6. **Trùng với chương khác** — ideas already covered elsewhere, with where.

Do not invent ideas to fill a heading; an empty heading is reported as a gap.
When the author approves the list, the next step is the outline (`/dan-y`); after
drafting, run `/kiem-tra-van`, `/kiem-tra-chinh-xac` and `/soi-lap-luan`.
