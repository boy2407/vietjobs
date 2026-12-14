---
name: kiem-tra-trinh-bay
description: "Check the layout of the thesis Google Doc against the university template — page margins, font and size, alignment, line spacing, indent, headings vs MỤC LỤC, figure/table captions and numbering, stale DANH MỤC HÌNH/BẢNG, tables split badly across pages (caption or header row stranded on another page), headings stranded at a page bottom, blurry or unreadable figures, stray fonts and emoji, English terms and proper names spelled inconsistently — and return a list of fixes with page numbers. Use this skill when the user asks to check the formatting or presentation of the report ('kiểm tra trình bày', 'căn lề', 'cỡ chữ', 'mục lục', 'bảng bị ngắt trang', 'hình mờ'), invokes /kiem-tra-trinh-bay, or before exporting the report for submission."
trigger: "Use this skill when the user asks to check the formatting or presentation of the report, invokes /kiem-tra-trinh-bay, or before exporting the report for submission."
version: 1
---

# Kiểm tra trình bày — the whole Doc, as it prints

[/kiem-tra-van](../kiem-tra-van/SKILL.md) checks what the text says; this skill checks how
the pages look. It reads the thesis Google Doc
(`18Dee72OQjqRkTHYu-vMBZmSZ1FKdpAOzrM3lQlo3pTw`) as structure (Docs API JSON) and as
printed pages (PDF export), measures, then **looks** at every flagged page. It lists
fixes; it changes the Doc only when the user asks.

The template is [docs/bao-cao/00-index.md](../../../docs/bao-cao/00-index.md) §4: A4,
margins left 3.5 / right 2.0 / top 3.0 / bottom 3.5 cm, Times New Roman 13 pt, line
spacing 1.5, first-line indent 1.27 cm, Heading 1 14–16 pt bold upper-case, captions
`Hình n.m: …` **below** the figure and `Bảng n.m: …` **above** the table. The constants
at the top of `check_layout.py` copy those values; when §4 changes, change them too.

## Steps

1. **Measure.** In a fresh scratchpad folder:

   ```bash
   /usr/bin/python3 .claude/skills/kiem-tra-trinh-bay/check_layout.py --out <scratchpad>/trinh-bay
   ```

   It fetches the Doc JSON and the PDF with `gws` (on an auth error: the user runs
   `gws auth login`) and writes `trinh-bay.md` / `.json`. Done when the report exists
   and names the revision it measured.

2. **Look.** The script reads positions and numbers; only eyes catch what a reader
   sees. Render each flagged page and every page holding a figure or a table:

   ```bash
   pdftoppm -f <p> -l <p> -r 60 -png <scratchpad>/trinh-bay/bao-cao.pdf <scratchpad>/trinh-bay/pg
   ```

   and view the PNG. Use the PDF page number (the first number in the report; the
   number printed in the footer follows in brackets). Per page, judge:
   - **Figure legibility**: axis labels, legend and in-figure text readable at print
     size (roughly ≥ 8 pt next to 13 pt body text), nothing cut off, no blur, colours
     that survive black-and-white printing. ppi alone does not settle it — a sharp
     image with tiny labels is still unreadable.
   - **Table breaks**: caption, header row and first body rows on one page; a table
     that has to continue repeats its header row; no single row split mid-cell.
   - **Stranded lines**: a heading or a one-line paragraph alone at a page bottom or top.
   - **Equations** (images): aligned, numbered `(n.m)` at the right, same size as text.

   Drop every script finding the image contradicts, and add what the image shows that
   the script missed. Done when every flagged page and every figure/table page was viewed.

   The Docs editor paginates differently from the PDF export (measured 2026-12-11:
   Bảng 3.3, 3.6, 3.7 and 4.13 had the header row alone at a page bottom on screen,
   but sat whole on one page in the export). The export is what *Tải xuống → PDF* and
   printing give, so it is the page this skill judges. When the author sends a
   screenshot from the editor, render the same table from the export, and report both.
   Docs cannot keep a whole table together. The only fix for a short table that starts
   at a page bottom is a page break before its caption, so do it last, once the text
   above stops changing, and check it on the renderer that will be submitted.

3. **Judge the terms.** Section 8 of the report lists Latin-script words (English
   terms, model names, acronyms, code) with their spellings and first use. For each:
   - one spelling everywhere (`CafeBERT`, not also `cafebert`; `macro-F1` vs `Macro-F1`
     only at a sentence start), code identifiers excepted;
   - an English term is explained in Vietnamese the first time it appears, or has a
     plain Vietnamese word the text could use instead;
   - acronyms are spelled out at first use; if the Doc has a DANH MỤC TỪ VIẾT TẮT,
     each acronym used is in it and each entry is used;
   - proper names (people, datasets, institutions, `Việt Nam`, `TP. Hồ Chí Minh`) are
     spelled and capitalised one way.
   The script cannot see English words that happen to look like Vietnamese syllables
   (`train`, `can`); catch those while reading section 8's contexts and the pages.

4. **Report** in Vietnamese, ordered by page:

   `Trang <PDF> (số in <n>) — <mục/hình/bảng> — <vấn đề> — <cách sửa trong Google Docs>`

   Then, separately: whole-document settings (margins, styles, DANH MỤC needing a
   refresh, headings numbered by hand) as one line each, and decisions only the author
   can make (renaming a term, shrinking a table, re-exporting a figure). Say which Doc
   revision and which PDF export were checked: page breaks are those of the Google
   Docs export, and a Word export can break differently, so re-run after any export
   to .docx.

## Fixing

Pages left partly empty (a figure or table pushed to the next page) go to
[/lap-trang-trong](../lap-trang-trong/SKILL.md), which measures them in the editor.

Only on the user's request, and only through
[quy-uoc-viet.md](../../../docs/bao-cao/quy-uoc-viet.md) §3 (revision-pinned
`batchUpdate`, `replaceAllText` when the text is unique). A repeating header row is
`pinTableHeaderRows`; a caption or heading that must stay with what follows is
`updateParagraphStyle` with `keepWithNext`. Refreshing DANH MỤC HÌNH/BẢNG is UI-only:
it goes to the author as a step. Figures are re-exported from the script that drew them
under `scripts/`, never by upscaling the PNG. After fixing, re-run steps 1–2.
