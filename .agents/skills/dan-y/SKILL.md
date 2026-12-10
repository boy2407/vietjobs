---
name: dan-y
description: "Build the outline (dàn ý) of one thesis chapter or section from an approved list of ideas — keep the headings fixed by the approved MỤC LỤC, place every idea under its heading, fix the order inside each heading (problem → idea → definition/formula → how the thesis used it), name the number, table or figure each part needs and its source, and flag gaps only the author can fill. Use this skill when the user asks to draw, write or build the dàn ý of a chapter or section, after /tim-y has produced an approved idea list, or invokes /dan-y."
trigger: "Use this skill when the user asks for the dàn ý of a chapter or section, has an approved idea list from /tim-y, or invokes /dan-y."
version: 2
---

# Dàn ý — outline of one chapter

Takes the idea list approved by the author (output of `/tim-y`) and arranges it into
an outline. It does not find new ideas and does not write prose. One chapter or
section per run. The next step after approval is drafting, then `/kiem-tra-van`,
`/kiem-tra-chinh-xac` and `/soi-lap-luan`.

## Input

- The chapter or section asked for.
- The approved idea list from `/tim-y` (in the conversation or a `tasks/` sheet). If
  there is none, run `/tim-y` first; do not outline from memory.
- The approved MỤC LỤC: `tasks/T25-muc-luc-v3.md` and the Google Doc
  (`18Dee72OQjqRkTHYu-vMBZmSZ1FKdpAOzrM3lQlo3pTw`). Headings and their order are
  fixed. Read the Doc's current headings and Chương 1 §1.10 too: the two copies must
  match (Rule 15). If the repo and the Doc disagree, report it and ask which wins; do
  not pick.
- `docs/bao-cao/quy-uoc-viet.md` for voice and scope rules.

## How to build it

1. **Headings.** Copy the heading tree from the MỤC LỤC exactly. Do not add, rename,
   merge or reorder. A needed new heading is proposed to the author at the end, not
   inserted.
2. **Place ideas.** Each approved idea goes under exactly one heading. An idea that fits
   two is placed where the reader first needs it, and the other heading gets a
   cross-reference ("xem mục x.y"). Ideas marked `có thể bỏ` stay out unless the author
   kept them.
3. **Order inside a heading**, for every concept or run:
   problem it solves → the idea in plain words → definition or formula → how the thesis
   used it → the measured result. Rule 10's five things must be covered for any run.
4. **One clause per heading** saying what the section holds, with its key measured fact.
   No section restates a table or another section; it points to it.
5. **Check sources silently**: every fact in a clause traces to a file (`metrics.json`,
   `summary.json`, a `sal17` row of `04-results.md`, a code path); a fact with no source
   becomes an open item. Figures: existing ones in `docs/figures/` only (Rule 7 item 5).
6. **Numbers that belong elsewhere** (data and system → Ch. 3, the system in §3.4;
   results → Ch. 4) are pointers, not content. Check the owner against the current
   MỤC LỤC.
7. **Failures** that were run keep their place, with their cause.

## Rules the outline must already satisfy

Only work that was done (Rule 11) · data of splits-sal17-11c only, no version names in
text · data described on the cleaned data (30.279 tin, Rule 8), pre-filter numbers
labelled `tệp gốc (47.707 tin)` · two tasks only (occupation, salary), `test` only for
the chosen model · no icons or markers · author's voice · Vietnamese number format · every
cross-reference points at a heading in the current MỤC LỤC · no mention of the closed
classical track (Rule 12).

## Output — same form as the approved outlines of Chương 3 and 4

The model is `tasks/T25-muc-luc-v3.md` (sections "Chương 3", "Chương 4"). Read those two
chapters before writing, and copy their style:

- A heading tree. Level 1 is `- **x.y Tên mục**: <one clause saying what the section
  holds>`; level 2 is `  - x.y.z <Tên>: <one clause>`. Each clause is a content line (what
  is done, with the key measured fact: size, setting, seed), not a topic word.
- Notes in italics in parentheses after the clause: where it moved from (`*(5.4 cũ)*`),
  the task it comes from (`*(theo T23.5c)*`), the measurement scope (`*(đo trên 30.279
  tin đã làm sạch, Rule 8)*`), why it was added.
- A selection reason closes a stage, on its own line: `→ **Lý do chọn**: <rule and the
  number>`.
- Open items are marked in the line itself with the number's source task, e.g.
  `⛔ (T23.11)`. This is allowed in the outline only; the chapter text carries no markers.
- Ends with **Điểm mở chờ tác giả**: numbered questions, each one decision
  (is this section kept, does a number exist yet, where does a section move).
- Chapter heading line is `### Chương n. TÊN IN HOA`.

Do not write per-idea evidence lines, opening and closing lines, or paragraph counts;
those belong to drafting. Evidence (file and number) is only in the clause when it is the
point of the section.

Example of the grain wanted:

```
### Chương 5. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN
- **5.1 Kết luận**
  - 5.1.1 Kết quả đạt được: mô hình chốt, điểm dev và test, hai mốc đối chiếu.
  - 5.1.2 Đối chiếu với mục tiêu: các mục tiêu ở mục `Mục tiêu của đề tài` (Chương 1), mỗi mục một câu và số đo.
```

After the tree, give only:
- **Bảng và hình của chương**: numbers in order, existing or not (existing figures only).
- **Điểm mở chờ tác giả**, as above.

Do not fill an empty heading with generic text; mark it with its missing task or number.
