---
name: lap-trang-trong
description: Fill page gaps in the thesis Google Doc — pages left partly empty because a figure, a table or a heading did not fit and was pushed to the next page — measured in the Google Docs editor exactly as the author sees it, then fixed top-down with the least content change first (image line spacing, moving a figure within its section, resizing it within readable limits, letting a table split), and only as a last resort by rephrasing or condensing a paragraph, which the author approves paragraph by paragraph. Use this skill when the user says pages are too empty or have big blank areas ('trống trang', 'trang bị trống', 'khoảng trống cuối trang', 'trình bày cho kín trang'), names page numbers with gaps, or invokes /lap-trang-trong.
---

# Lấp trang trống — measure in the editor, fix with the smallest change

[/kiem-tra-trinh-bay](../kiem-tra-trinh-bay/SKILL.md) finds layout problems; this skill fixes one kind of them:
a page that ends early because what comes next did not fit. The thesis Doc is
`18Dee72OQjqRkTHYu-vMBZmSZ1FKdpAOzrM3lQlo3pTw`.

**Measure in the editor, not the PDF.** The Docs editor and the Docs PDF export paginate
differently: on 2026-12-14 printed pages 36, 37, 47 and 48 were 2–6 % blank in the export
but 18–35 % blank in the editor, and the author reads the editor. The PDF is a cross-check
only. The final file is Word, which paginates differently again: say so in every report.

## Steps

1. **Open the Doc.** It is readable by anyone with the link, so the built-in browser
   works without signing in: `preview_start` with
   `https://docs.google.com/document/d/18Dee72OQjqRkTHYu-vMBZmSZ1FKdpAOzrM3lQlo3pTw/edit`.
   Claude in Chrome (`mcp__claude-in-chrome__*`) works too if it is connected.

2. **Measure.** Read [editor_pages.js](editor_pages.js) and pass its whole text to the
   browser's `javascript_tool`. It scrolls page by page and returns `[page, blank %]` for
   every page. Editor page = PDF page; the printed number in the footer is page − 12 while
   the front matter stays 12 pages (check one footer on a screenshot if it changed).
   If it returns `FAIL…` or `null` rows, scroll to the page and judge a screenshot by eye.
   Spot-check the worst page on a screenshot every run.

   To re-measure without pasting the file again, define it once per page load as
   `window.__m = async () => {…}` (the file body) and call `await window.__m()`; the
   viewer picks up edits live within a few seconds, a reload drops the function.

   A **gap** is a page more than **10 %** blank. Not gaps: front matter, the last page of a
   chapter, and a page whose next page starts with "Chương n.".

3. **Diagnose each gap**, top-down. Scroll to the gap page and the top of the next page,
   take a screenshot, and name what was pushed over:
   - a **figure** taller than the space left;
   - a **table kept whole** (its cells have `keepWithNext`) or one that may not split;
   - a **heading chain**: a heading, its first line and a caption kept with what follows;
   - an image or equation paragraph still at line spacing 1.5.

4. **Fix one gap at a time, top-down, and re-measure after every change.** Every fix moves
   the pages after it, so a later gap may vanish or a new one appear. Use the first option
   that closes the gap (blank ≤ 10 %) without opening a bigger one further down:

   | # | Fix | Command (`/usr/bin/python3 .claude/skills/lap-trang-trong/layout_ops.py …`) | Who decides |
   |---|---|---|---|
   | 1 | Line spacing 1.0 on image-only paragraphs (1.5 makes the image line half again as tall) | `img-spacing` | apply |
   | 2 | Move the figure past the next paragraph(s) of the **same section**, so text fills the gap | `fig-down "Hình n.m:" "<start of the paragraph to sit after>"` | apply |
   | 3 | Move the figure up to just after its first mention ("Hình n.m" in the text) | `fig-up "Hình n.m:" "<start of that paragraph>"` | apply |
   | 4 | Shrink the figure, never below 0.8 (labels are 6–7 pt already); or shrink the figure *above* the gap so the next block fits | `resize "Hình n.m:" 0.85` | apply |
   | 5 | Let a table split with a pinned header, only if each page then holds ≥ 3 body rows; otherwise keep it whole | `table-keep "Bảng n.m:" off` / `on` | apply |
   | 6 | Rephrase or condense a paragraph on the gap page or the page before, or turn a short list into prose or the reverse | edit text (below) | **author approves each paragraph** |

   Each command fetches the Doc, finds paragraphs by text, and sends one `batchUpdate`
   pinned to the revision it read. Run it with `--dry-run` first when unsure. If it fails
   with a revision mismatch, the author is editing: run it again. It refuses a target that
   is a heading, a scale below 0.8, a prefix that matches more than one paragraph, and it
   removes any list bullet the moved figure would inherit (that bug once printed "6." and
   "7. Hình 4.1").

   After each change, wait a few seconds and run step 2 again. If a move makes a later
   page worse, move the figure back (`fig-down`/`fig-up` to its old neighbour) and record
   that the gap cannot be closed by layout.

   A page that turns **100 % blank right before "Chương n."** is an empty paragraph before
   the chapter heading spilling onto its own page (the heading already breaks the page):
   delete that empty paragraph with a revision-pinned `deleteContentRange`.

5. **Text changes (option 6) — only with approval.** For each paragraph, show the author:
   the page, the current text, the proposed text, and how many lines it saves. Rules:
   - keep every point, number, citation `[n]`, cross-reference (mục, Hình, Bảng) and term;
   - add no new claim and no number without a source (Rule 7);
   - follow [quy-uoc-viet.md](../../../docs/bao-cao/quy-uoc-viet.md) (author's voice, no
     bold lead-ins, Vietnamese number format);
   - never bring back content the author cut, and do not propose cutting whole points:
     condensing changes the wording, not what is said.
   Write an approved paragraph with `replaceAllText` when the old text is unique (§3 of
   quy-uoc-viet.md), then re-measure.

6. **Never:** move a figure out of its section, between a heading and its first paragraph,
   or before the section that discusses it; put a caption above a figure or below a table;
   touch the page breaks before "Chương n."; change a number.

7. **Sync and record.** Mirror every figure move and every approved text change in the
   matching `docs/bao-cao/*.md` (Rule 15); sizes, line spacing and table settings live only
   in the Doc. Cross-check with a PDF export
   (`.claude/skills/kiem-tra-trinh-bay/check_layout.py --out <dir>`, then
   `.venv/bin/python …/layout_ops.py measure-pdf <dir>/bao-cao.pdf`) and note where it
   disagrees with the editor. Log what changed in the active task sheet and commit in
   steps of about 100 lines.

## Report

In Vietnamese, by printed page number: what was pushed over, what was done, the blank %
before → after in the editor. Then: gaps that remain and why, text changes waiting for
approval (each with before/after), and the reminder that Word will paginate differently.
