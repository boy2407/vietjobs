---
name: dan-y
description: "List the points (ý) of one thesis chapter as an editable outline file, so the author can cut, add, reorder points and write a direction for each section; /viet-lai then rewrites the chapter from it. Use this skill when the user asks to list, outline or summarise the points of a chapter of the report ('liệt kê ý', 'dàn ý chương'), or invokes /dan-y."
trigger: "Use this skill when the user asks to list, outline or summarise the points of a chapter of the report ('liệt kê ý', 'dàn ý chương'), or invokes /dan-y."
version: 1
---

# Dàn ý — one chapter becomes an editable list of points

Step 1 of two. This skill turns **one chapter** into an outline the author edits by
hand; [`viet-lai`](../viet-lai/SKILL.md) is step 2 and rewrites the chapter from the
edited outline. This skill only reads the chapter: it never edits the chapter or the Doc.

"All chapters" means one outline file per chapter, each built and committed separately.

## Steps

1. **Read the current chapter.** The Google Doc is the copy the author works in
   (`18Dee72OQjqRkTHYu-vMBZmSZ1FKdpAOzrM3lQlo3pTw`): export it as text (Drive connector
   `download_file_content` with `text/plain`, or `gws`), note its `revisionId`, and cut
   the chapter from its `Chương N.` heading to the next chapter's. Also read the MỤC LỤC.
   If the Doc cannot be read, use the repo file and say so in the outline header:

   | Chương | Repo file |
   |---|---|
   | 1 | `docs/bao-cao/02-chuong-1-gioi-thieu.md` |
   | 2 | `docs/bao-cao/03-chuong-2-tong-quan.md` |
   | 3 | `docs/bao-cao/04-chuong-3-phuong-phap.md` |
   | 4 | `docs/bao-cao/05-chuong-4-thuc-nghiem.md` (the part under `# CHƯƠNG 4`) |
   | 5 | `docs/bao-cao/06-chuong-5-he-thong.md` |
   | 6 | `docs/bao-cao/07-chuong-6-ket-luan.md` |

   If the chapter has headings but no text in the Doc, stop and use
   [`tim-y`](../tim-y/SKILL.md) instead: it finds the points in the repo.

   Save the cut chapter text verbatim to `tasks/dan-y/chuong-N.goc.txt`. `viet-lai`
   keeps untouched sections from this snapshot and uses it to spot Doc edits made
   in between.

2. **Extract the points.** Walk the chapter paragraph by paragraph. A **point** is one
   claim the paragraph makes, in one short Vietnamese sentence: what it says, not how
   it says it. A paragraph with three claims gives three points; a sentence that only
   links two claims gives none. Tables, figures and equations each become one point
   naming what they show. Keep every number that carries a claim, with its source
   (`metrics.json`, `summary.json`, `manifest.json`, a `sal17` row in `04-results.md`)
   if the chapter gives one, else `nguồn: chưa ghi`.
   Done when every paragraph, table, figure and equation of the chapter maps to at
   least one point, and no point says something the chapter does not.

3. **Write `tasks/dan-y/chuong-N.md`** in exactly this layout, Vietnamese throughout:

   ```markdown
   # Dàn ý Chương N. <TÊN CHƯƠNG>

   Nguồn: Google Doc, revisionId <id>, đọc ngày <YYYY-MM-DD> (bản gốc: chuong-N.goc.txt)

   Cách sửa:
   - Xóa một dòng ý để bỏ ý đó. Thêm một dòng "- " để thêm ý (không cần mã).
   - Kéo dòng lên xuống để đổi thứ tự; kéo sang mục khác để chuyển mục.
   - Sửa câu của một ý để đổi nội dung ý đó.
   - Ghi dưới đề mục "> Hướng: ..." để đổi cách viết cả mục (gọn hơn, thêm ví dụ, đổi giọng...).
   - Ghi dưới một ý "  > ..." để ghi chú riêng cho ý đó.
   - Sửa dòng đề mục để đổi tên mục; thêm dòng "## ..." để thêm mục.

   > Hướng chung:

   ## N.1. <Tên mục>
   > Hướng:
   - [N.1-1] <ý> (<số> — <nguồn>)
   - [N.1-2] [Bảng N.1] <bảng cho thấy gì>
   ### N.1.1. <Tên tiểu mục>
   > Hướng:
   - [N.1.1-1] <ý>
   ```

   The code `[section-k]` ties each point back to its paragraph in the snapshot; the
   author never has to write one. Headings follow the MỤC LỤC exactly.

4. **Commit the two files untouched**, message `dan-y: chương N (revisionId <id>)`.
   That commit is the baseline: `viet-lai` reads the author's edits as the diff
   against it. Commit before the author edits anything.

5. **Hand over.** Tell the author, in two or three lines: the file path, how many
   points per section, and any points with `nguồn: chưa ghi`. When done editing, the
   author runs `/viet-lai N`.
