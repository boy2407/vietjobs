---
name: tim-y
description: "Find the points (ý) for a thesis chapter that has headings but no text yet — read the MỤC LỤC, search the repo for what was actually done and measured under each heading, and write the same editable outline file /dan-y writes, every point with its source; /viet-lai then writes the chapter from it. Use this skill when the user asks to find content or build an outline for an empty or unwritten chapter or section ('tìm ý', 'tìm ý viết dàn ý'), invokes /tim-y, or when /dan-y finds the chapter empty in the Doc."
trigger: "Use this skill when the user asks to find content or build an outline for an empty or unwritten chapter or section ('tìm ý', 'tìm ý viết dàn ý'), invokes /tim-y, or when /dan-y finds the chapter empty in the Doc."
version: 1
---

# Tìm ý — build an outline for a chapter that is not written yet

[`dan-y`](../dan-y/SKILL.md) lists the points of a chapter that already has text.
This skill is its sibling for a chapter whose headings exist but whose text does not:
it finds the points in the repo instead of in the chapter. The output is the same
outline file, so [`viet-lai`](../viet-lai/SKILL.md) writes the chapter from it. This
skill only reads: it never edits the chapter or the Doc.

Read [`docs/bao-cao/quy-uoc-viet.md`](../../../docs/bao-cao/quy-uoc-viet.md) first. Its
rules decide what may become a point: only work that was done, only split scheme v3
(`splits-sal17-11c`, run ids with `sal17`), only the chosen model on `test`.

## Steps

1. **Read the headings.** Export the Doc (`18Dee72OQjqRkTHYu-vMBZmSZ1FKdpAOzrM3lQlo3pTw`)
   as text with `gws`, note its `revisionId`, and copy the chapter's headings from the
   MỤC LỤC. Save whatever text the chapter has in the Doc (often only the heading)
   verbatim to `tasks/dan-y/chuong-N.goc.txt`.

2. **Collect the author's cuts.** Read the `> Không bao giờ ghi lại` lines of every
   other outline in `tasks/dan-y/`. Nothing on those lists becomes a point here, unless
   the list itself says that item belongs in this chapter.

3. **Find candidate points per heading.** For each heading, search in this order and
   stop a heading once its points are covered:
   1. drafts written for this chapter: `tasks/T29-nhap-*`, the matching part of the
      repo chapter file (the table in `dan-y` step 1), task sheets in `tasks/` named
      by the heading's topic;
   2. results: `sal17` rows of `docs/04-results.md`, `artifacts/<run_id>/metrics.json`
      and `config.json`, `artifacts/eda/*.json`, `docs/adr/`;
   3. the living notes in `docs/` (`06-baseline-dl.md`, `10-danh-gia-ngoai.md`, ...).
   Keep a candidate only if it was done on v3 and its number has a file behind it.
   Drop anything measured only on an older split, never run, or named in step 2.

4. **Write `tasks/dan-y/chuong-N.md`** in the exact layout of `dan-y` step 3, with two
   differences: the header line reads `Nguồn: MỤC LỤC của Google Doc, revisionId <id>,
   đọc ngày <YYYY-MM-DD>; ý tìm trong repo (chương chưa có chữ trên Doc)`, and every
   point ends with the file it came from (`— nguồn: <path>`). A heading with no
   candidate gets the single line `- (chưa tìm thấy ý trong repo)`.
   Done when every MỤC LỤC heading of the chapter is present and every point names a
   file.

5. **Commit the two files untouched**, message `tim-y: chương N (revisionId <id>)`.
   `viet-lai` reads the author's edits as the diff against this commit; it finds the
   baseline with `--grep='^\(dan-y\|tim-y\): chương N'`.

6. **Hand over.** Tell the author, in two or three lines: the file path, how many
   points per section, and which headings found nothing. When done editing, the
   author runs `/viet-lai N`.
