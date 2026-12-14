# 044 — Skill `tim-y` và dàn ý Chương 4

Mục tiêu: Chương 4 trên Doc chỉ có đề mục. Tác giả yêu cầu (2026-12-09) đọc MỤC LỤC và tìm ý trong repo, và tạo skill cho việc này.

- [x] `.claude/skills/tim-y/SKILL.md`; `dan-y` chuyển sang `tim-y` khi chương trống; `viet-lai` nhận mốc `tim-y:`
- [x] `tasks/dan-y/chuong-4.md` + `chuong-4.goc.txt`, commit mốc
- [x] Tác giả sửa dàn ý, chạy `/viet-lai 4`
- [x] Viết Chương 4 vào `docs/bao-cao/05-chuong-4-thuc-nghiem.md` và Doc
- [ ] Tác giả quyết 4.7.4 (trống), tên mục 4.8.2, trích dẫn SCE/GCE/nhãn mềm; bấm làm mới MỤC LỤC và danh mục bảng

## Nhật ký

- 2026-12-09 — Dàn ý Chương 4 dựng từ repo, chỉ số v3 có tệp nguồn; số chính của mô hình chốt, RNN, Dense, sàn đã đối chiếu với metrics.json. Bỏ các số không có tệp (t24-logit-adjust.json, t24-semantic.json, variance-v3.json không có trong repo). 4.7.4 và 4.8.2 chưa có ý cho mô hình chốt.
- 2026-12-09 — Tác giả bỏ cụm "hạt giống": dàn ý Chương 4 đổi thành "chạy 5 lần" / "chạy một lần"; trên Doc sửa hai câu ở Chương 1 ("mỗi cấu hình chạy 5 lần") và Chương 2 mục 2.4.2 ("khi chạy lại nhiều lần") bằng replaceAllText có requiredRevisionId. Hai câu này không có trong tệp repo Chương 1, 2 (repo lệch Doc từ trước).
- 2026-12-09 — `/viet-lai 4`: thay phần `# CHƯƠNG 4` cũ (số bộ chia cũ) trong repo bằng bản viết từ dàn ý. Bỏ khỏi bài vì không có tệp: điều chỉnh logit 0,4532; 799 tin ngắn (logs/t23-chunk-gate.txt không có).
- 2026-12-09 — Ghi Doc: chèn 94 đoạn sau đề Chương 4 (một batchUpdate có requiredRevisionId, đặt kiểu từng đoạn, 23 chỉ số dưới), rồi tạo và điền 12 bảng (Bảng 4.1–4.12). Đối chiếu: xuất Doc, mọi đoạn văn, chú thích và ô bảng của repo đều có trong Doc, không còn chỗ giữ chỗ. Kết quả: khớp.
- 2026-12-11 — author asked to write 4.7.4 to the Doc. Prose (5 paragraphs) built from outline points 4.7.4-1..4;
  every number re-read from `predictions_dev.parquet` (pyarrow 26.0.1 installed in `.venv`) and `dev.csv` rows
  42/114/990. Written under the Doc's 4.7.4 heading with `requiredRevisionId`, NORMAL_TEXT justified; re-read
  matches. Same text plus source block in `05-chuong-4-thuc-nghiem.md`. 4.7.4 is no longer empty; 4.8.2 still open.
- 2026-12-11 — `/kiem-tra-van` on 4.7.4 and 4.8.3 found 8 issues; author approved fixes 1–7. Applied as 9
  `replaceAllText` edits on the Doc (each string checked unique first, `requiredRevisionId`): "hạt giống" removed
  (banned in the Ch.4 outline), train-loss claim limited to the final model, "phương sai nhỏ" limited to the Dense
  head, "(mục 4.2)" → "(mục 4.2.3)", 4.10 now points to 4.8.3 instead of repeating epochs and the sd range, 4.7.4's
  last sentence points only tin 2 at 4.8.1. Re-read: 0 old strings left, 9/9 new present. Same edits in
  `05-chuong-4-thuc-nghiem.md` and `T29-nhap-4.8.3.md`. Open for the author: bias not measured in 4.8.3; 4.8.2 scope.
- 2026-12-11 — `/viet-lai 4` written to the Doc (revisionId AHj4eMSRdFNb0wguWqcm… after the write). Rebuilt 4.8–4.10
  from `05-chuong-4-thuc-nghiem.md`: 4.8.1 is now bias/variance, 4.8.2 classification errors, 4.8.3 salary bands;
  Bảng 4.12 (F1 per class), 4.13 (five pairs), 4.14 (salary bands) recreated with the old table style; figure
  captions Hình 4.3–4.12 placed with an empty centred line above each for the author to paste the image
  (`docs/figures/bv/`). MỤC LỤC 4.8.1–4.8.3 renamed, 4.7.4 and Chương 5 references updated (5 strings, each 1 match).
  Sync check: Doc export vs repo, 4.8 through 4.10 — 60/60 blocks equal (headings, paragraphs, captions, tables);
  4.7.4 and Chương 5 references present once each. Not checked: images (not in the Doc yet), DANH MỤC HÌNH/BẢNG
  (author refreshes).
- 2026-12-11 — Images for Hình 4.3–4.12 inserted into the Doc (author approved the temporary Drive link): 10 PNGs
  uploaded to the private Drive folder `bao-cao-hinh-chuong-4-tam` (id 1973_C1CRfqRyad5OBiQh6tNNhVz6jN6X), shared
  "anyone with link" only for the insert, permissions removed right after (re-checked: none public). Width 430 pt,
  confusion matrices 400 pt. Header rows pinned on Bảng 4.12–4.14. `/kiem-tra-trinh-bay` re-run: no figure without
  an image in Ch.4; Bảng 4.14 still spans two pages (header repeats). Open: text inside the bv figures prints at
  about 5–6 pt (drawn 10 in wide, placed at about 6 in) — needs a re-export at about 6.5 in wide.
- 2026-12-11 — Figures redrawn at 6.5 in wide (`t29_figs_483.py`, `t29_figs_tuan9.py`; confusion-matrix text 7–8 pt,
  legends of Hình 4.4 and 4.6 moved off the data labels, Hình 4.7 labels "Đầu Dense/RNN"). Same Drive files updated,
  shared only during the replace, unshared after (re-checked: none public). Images in the Doc replaced: width 430 pt,
  confusion matrices 451 pt. PDF re-checked: figure text prints at about 9 pt (matrix numbers about 7 pt); Bảng
  4.13 and 4.14 span two pages with the header row repeated.
- 2026-12-11 — Five page-break fixes on the Doc (author approved): keep-with-next on the one-line paragraph after
  heading 4.2 (heading now sits with Bảng 4.1), header row pinned on Bảng 4.4, rows of Bảng 4.13/4.14 set to not
  overflow pages plus keep-with-next on all but the last row, Hình 4.8 re-inserted at 420 pt (temporary Drive
  share, removed). Re-export: 4.2 with Bảng 4.1 on one page, Bảng 4.13 on one page, Hình 4.8 on the page after
  Bảng 4.12. Bảng 4.4 and 4.14 still span two pages with the header repeated; side effect: Bảng 4.2 now spans
  pages 47–48 with its header repeated.
- 2026-12-11 — /kiem-tra-van chương 4 on the Doc: 14 findings. Author decisions applied to repo and Doc:
  Bảng 4.8 keeps only the five multi-task RNN models used for the choice (hidden-100 multi-task columns
  dropped, no size in headers; 4.2.2 says the small size is for single-task RNN); SCE/GCE rows and sentence
  dropped from 4.6, Bảng 4.9 renamed "Nhãn mềm so với cách gốc"; 4.7 renamed "Kết quả của mô hình chốt"
  (heading, MỤC LỤC, §1.10 in the Doc). Repo 4.1–4.7 first synced to the author's Doc wording (nơ-ron,
  kích thước ẩn). Sync check: 113 Doc paragraphs of Ch.4, all match the repo except equation subscripts.
  Open: Doc Ch.2 still says four label-noise methods (nhãn mềm, GCE, SCE, điều chỉnh logit) with results
  in 4.6; repo Ch.2 still defines GCE/SCE (2.11, 2.12) while the Doc does not.
- 2026-12-11 — Doc Ch.2 (label smoothing paragraph): "bốn cách khác … (nhãn mềm, GCE, SCE, điều chỉnh logit)"
  replaced by "Đề tài còn thử nhãn mềm cho nhãn không chắc chắn; cách này không được dùng, kết quả ở mục 4.6."
  Re-export: no GCE/SCE/"điều chỉnh logit" left in the Doc. The repo Ch.2 file has no such sentence (it is
  behind the Doc in this paragraph and still defines GCE/SCE as 2.11, 2.12): Ch.2 repo↔Doc sync is still open.
- 2026-12-11 — Ch.2 repo synced to the Doc (author's version). The repo file had an older five-section layout
  (2.1 bài toán, 2.2 công trình liên quan, 2.5 GCE/SCE...); it now holds the Doc text: 2.1–2.4 with 14
  subsections, Bảng 2.1, formula (2.1). Check: all 41 body paragraphs of Doc Ch.2 match the repo.
  Dropped with the old layout: four `Nguồn số liệu` blocks (they described sections that no longer exist).
  `08-tai-lieu-tham-khao.md` links to the removed §2.2 repointed to Ch.1 §1.4 (where related work now is).
  Open: Doc MỤC LỤC shows "2.3.1. Phân loại ngành: Cross-Entropy…" and "2.3.2. Dự đoán lương: SmoothL1…"
  with a colon, the body headings have none; AGENTS.md Rule 7 still says papers go in "Table 2.1 in
  03-chuong-2".
- 2026-12-11 — Colon added to headings 2.3.1 and 2.3.2 in the Doc body and the repo; they now match the MỤC LỤC.
- 2026-12-11 — /kiem-tra-van chương 2: 14 findings, all applied (author approved) to repo and Doc:
  token-level vectors of the chosen model; PhoBERT intro and tutorial sentence; Dense parameters moved to a
  pointer to 4.2.1; multi-task sentence; salary-band weights in 2.2.3 replaced by a pointer to 2.3.2; 2.3 title
  "làm mượt" → "làm mịn" (heading + MỤC LỤC); label smoothing named with its 0,05 and the 95,3125 % arithmetic;
  soft labels defined in one sentence, the [21]–[23] reasoning moved to 4.6; "hệ số lệch" (as in 3.3.2) instead
  of "độ lệch"; band numbers replaced by the 4,24 ratio + Bảng 4.2; second baseline = dò tuyến tính; weight decay
  glossed; 2.4.2 now defines bias/variance as measured in 4.8.1 and separates seed stability; 2.4.3 points to
  3.2.1 and 4.6. Re-export: no old text left, every new sentence present, 38 Ch.2 paragraphs match the repo.
- 2026-12-11 — /kiem-tra-van chương 3: 12 findings, all applied (author approved) to repo and Doc. 3.2.2: dropped the
  fourth "only PhoBERT is segmented" sentence, phúc lợi reason joined to the masking sentence, "vẫn còn thấy mức
  lương của mình" → "mức lương vẫn còn lộ trong văn bản" (also 4.8.3); 3.2.3 test sentence points to 4.1; Bảng 2.1
  now uses 28,9 lần (mục 3.3.1) instead of the train-only 30,6; Bảng 3.5 "p95" → "Phân vị 95 %"; 3.4.1 blocks 3–4
  without layer sizes (pointer to Hình 4.2 and mục 4.2), dropped "Sai số lương chỉ tính trên tin có công bố lương";
  "BiGRU‖BiLSTM→CNN" written out in 3.4.2, Bảng 3.7 and the Doc's Ch.1 (repo Ch.1 has no such sentence);
  Bảng 3.7 "trung bình bốn lớp ẩn cuối" moved to the Kế thừa column (no run measures it as a gain); "1024" →
  "1.024" everywhere in the Doc (repo: prose and tables only, run ids untouched); Bảng 3.1 unused columns glossed.
  Check: no old text left in the Doc, all new text present, 49 Ch.3 paragraphs match the repo.
- 2026-12-11 — /kiem-tra-van chương 1: 12 findings, all applied on the Doc (author approved): display names instead
  of column labels in 1.2; pointers to 3.3.2–3.3.4 for data numbers; "hệ số lệch"; field names as in Bảng 3.1;
  "Bi-GRU‖Bi-LSTM→CNN" written out; 1.5 confusion now the chosen model (105 errors between du lịch and kinh doanh,
  mục 4.8.2) instead of 74/36/42 from an older RNN; accuracy sentence matches Bảng 4.11; 67,4 % (Bảng 3.5);
  second baseline = dò tuyến tính in 1.6 and 1.8; typo "Giai đo2ạn"; only nhãn mềm in 1.8; "5 lần chạy";
  third contribution states 3,2 % and the 0,8133 ceiling. Repo Ch.1 (old 9-section layout) rebuilt from the Doc:
  10 sections, 34 paragraphs match. Note: AGENTS.md Rule 11 still points objectives to "§1.2" (now §1.6).
- 2026-12-12 — /kiem-tra-van chương 5: 9 findings, all applied on the Doc and the repo (author approved):
  5.1.1 paragraphs on model choice and baselines cut to one sentence each (pointers to 4.5.2, Bảng 4.11);
  Bảng 5.1 row (4) now dò tuyến tính (+0,0482 macro-F1, −0,72 triệu MAE, mục 4.7.3) instead of the unsourced
  0,0129 vs Dense; row (2) notes BamiBERT ties CafeBERT on the RNN head; masking wording as in 3.2.2/4.8.3;
  two limitation pointers 5.1.1 → 4.8.1; VietJobs-37K crosswalk sentence dropped from the salary limitation;
  future-work item 8 no longer repeats 1,051/3,480. Doc re-exported: no old string left; Ch.5 Doc vs repo,
  43 paragraphs match. Doc comment "format lại" on the chapter title left for the author.
- 2026-12-12 — /kiem-tra-trinh-bay chương 5 (PDF pages 72–76): no bad page break, Bảng 5.1 on one page. Fixed on
  the Doc (author approved): chapter title "Chương 5." unbolded with a tab, as in Ch.1–3; tab after the number in
  5.1, 5.2, 5.3; the nine future-work items turned into an auto-numbered list with a hanging indent (PDF
  re-rendered and viewed). Text unchanged, so repo Ch.5 needs no edit. Left for the author in the Docs UI:
  refresh DANH MỤC HÌNH/BẢNG (still the old "Bảng 5.1–5.17"), Ch.4 title still in the old manual style.
- 2026-12-12 — Ch.4 layout (author approved): title "Chương 4." unbolded with a tab, and a tab after the number
  in the ten level-2 headings 4.1–4.10, matching Ch.1–3 and Ch.5. PDF re-exported (still 80 pages), page 45 viewed.
  Text unchanged; repo needs no edit.
- 2026-12-12 — /kiem-tra-trinh-bay chương 4, fixes applied (author approved): non-breaking space before "%" after
  a digit, 91 places across the Doc (checked in the Doc JSON; the text export shows it as a plain space);
  "cross-entropy" → "Cross-Entropy" in 4.2 (Doc and repo); page break before Bảng 4.2 and Bảng 4.14 captions and
  before headings 4.4.2, 4.5, 4.5.2, 4.7 so that no Ch.4 table splits (layout script: Ch.4 clean, 82 pages).
  Cost: pages 52, 54, 55, 57 end with blank space. Table cells re-set to START via the API, but the PDF still
  stretches wrapped cell text (Bảng 4.1, 4.11, 4.12, 4.13): needs Ctrl+Shift+L in the Docs UI. Seen in passing:
  Bảng 3.5 header cells too narrow ("Phân vị 95 %" breaks mid-word); Bảng 3.4 header row not pinned.
- 2026-12-12 — Ch.3 tables (author approved): Bảng 3.4 header row pinned (it still spans pages 35–36, header now
  repeats); Bảng 3.5 column widths reset (74/50/44/48/44/60/58/59 pt, same 437 pt total) and header row centred,
  so no word breaks mid-word any more ("CafeBERT", "Phân vị"). PDF re-exported (82 pages), pages 35–36, 40 viewed.
- 2026-12-12 — /kiem-tra-trinh-bay chương 3, fixes applied (author approved): 3.4.1 steps 3–4 lead words bolded;
  3.4.1 and 3.4.3 lists now auto-numbered with a hanging indent; Bảng 3.3 and 3.6 set to the 437 pt text width;
  page break before heading 3.3.2 so Bảng 3.4 sits whole on page 36 (first attempt landed on the MỤC LỤC entry
  "3.3.2." — removed the same session, TOC page checked); Hình 3.1 and 3.4 redrawn by scripts/eda_v3.py with the
  display names of Bảng 4.12 and 9 pt labels (numbers unchanged, other eda-v3 figures byte-identical), replaced
  in the Doc through a temporary Drive share, share removed and verified. Layout script: no table splits anywhere,
  82 pages. Still for the author in the Docs UI: stretched cell text (Bảng 3.2, 3.6, 3.7, 4.1, 4.11–4.13),
  refresh DANH MỤC HÌNH/BẢNG.
- 2026-12-14 — TÓM TẮT KHÓA LUẬN cut to one page (author approved): 414 → 329 words; dropped the repeated 71,5 %;
  fixed three mismatches with the chapters (split was described as "theo nhóm tin đăng lại" — 3.2.3 stratifies by
  ngành; second baseline = dò tuyến tính; masking applies to the model input, not only the salary model); MAE
  written 3,480 / 3,847 / 5,994 / 5,586 as in Ch.4. Written to the Doc with the red phrase kept; PDF page 13
  holds the whole abstract with "Từ khóa", Ch.1 starts on page 14. Repo 01-phan-dau.md: stale abstract replaced
  by the Doc text (5 paragraphs match). Noted: the page breaks set on 2026-12-12 (3.3.2, 4.4.2, 4.5, 4.5.2, 4.7,
  Bảng 4.2/4.14 captions) are no longer in the Doc — not touched; the Doc is now 78 pages.
