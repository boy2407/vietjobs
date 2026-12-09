---
name: viet-lai
description: "Rewrite one thesis chapter from the outline the author edited after /dan-y — apply every cut, added, moved or reworded point and every 'Hướng' note, keep untouched sections as they were, check the draft, then sync repo and Google Doc after the author approves. Use this skill when the user asks to rewrite a chapter from its edited outline ('viết lại theo dàn ý'), or invokes /viet-lai."
trigger: "Use this skill when the user asks to rewrite a chapter from its edited outline ('viết lại theo dàn ý'), or invokes /viet-lai."
version: 1
---

# Viết lại — rewrite a chapter from the author's edited outline

Step 2 of two, after [`dan-y`](../dan-y/SKILL.md). Input: `tasks/dan-y/chuong-N.md`,
edited by the author, plus its snapshot `tasks/dan-y/chuong-N.goc.txt`. Read
[`docs/bao-cao/quy-uoc-viet.md`](../../../docs/bao-cao/quy-uoc-viet.md) first: its
writing rules govern every sentence written here.

## Steps

1. **Read the author's edits.** Find the baseline commit
   (`git log --format=%H --grep='^\(dan-y\|tim-y\): chương N' -n1 -- tasks/dan-y/chuong-N.md`;
   `tim-y` makes it for a chapter that had no text yet) and
   diff the outline against it, working tree included. Turn the diff into an **edit
   list**, one row per change, by type: point removed, point added, point reworded,
   point moved (same code, new place), heading renamed or added, `> Hướng` note,
   per-point `> ...` note, `> Hướng chung`.
   Done when every changed line of the diff is a row. Show the author the edit list
   with your reading of each note, and ask only about notes with two plausible readings.

2. **Check the Doc did not move.** Export the chapter from the Doc again and compare
   it with `chuong-N.goc.txt`. A paragraph the author edited in the Doc after the
   outline was made is a conflict (Rule 15): name it and ask which version to keep.

3. **Find sources for new content.** Every added or reworded point that carries a
   number or a factual claim gets its source: the line of code, `config.json`,
   `metrics.json`, `artifacts/eda/*.json`, `manifest.json`, or a `sal17` row in
   `docs/04-results.md`. A point with no source, or about work never run, is listed
   for the author and left out of the text. A point that needs a citation never read
   is listed too; never write an author, title, venue or year from memory.

4. **Draft the chapter.** Section by section, in outline order:
   - A section with no row in the edit list keeps its text from the snapshot, word
     for word.
   - A changed section is rewritten so each remaining point becomes prose in its
     outline order, following its `> Hướng` note and `> Hướng chung`. Reuse the
     snapshot's sentences for points that did not change.
   - Removed points disappear with every sentence, table row and cross-reference
     that only served them.
   Write the draft into the repo chapter file (the table in `dan-y` step 1), keeping
   the parts of that file outside the chapter as they are.

5. **Check the draft.** Run `/kiem-tra-van` and `/kiem-tra-chinh-xac` on it, fix what
   they find, and re-run until both come back clean. If a heading was added, renamed,
   removed or moved, also update the MỤC LỤC, §1.9 (`Cấu trúc khóa luận`) and
   `docs/bao-cao/00-index.md` together (Rule 15 item 2).

6. **Author review.** Show the author, per changed section, the edit-list rows and the
   new text, plus the list from step 3. Write nothing to the Doc before the author
   approves.

7. **Write to the Doc and sync.** After approval, write the approved text to the Doc
   following `quy-uoc-viet.md` §3 (`requiredRevisionId`, `replaceAllText` where the
   string is unique). Export the Doc again and confirm the chapter matches the repo
   file. Record the chapters compared, the result and the date in the active thesis
   task sheet under `tasks/`.

8. **Close the outline.** Commit the repo chapter and the edited outline, message
   `viet-lai: chương N`. The next `/dan-y N` starts from the new text.
