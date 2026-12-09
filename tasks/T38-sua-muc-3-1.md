# T38 — Làm rõ mục 3.1

## Goal
Revise §3.1 only, keeping the native table and measured values; move file-reading details to Appendix B. Mirror the approved change in the repository and Google Doc.

## Checklist
- [x] Read both current copies and compare §3.1.
- [x] Back up the Google Doc before editing.
- [x] Revise §3.1 and move the technical details to Appendix B in both copies.
- [x] Verify prose, factual sources, and read back the edited Doc.
- [x] Check the table of contents and §1.10; record existing structural differences.

## Done criteria
The changed passages match in both copies, the native table is preserved, and remaining manuscript differences are recorded without changing other sections.

## Progress
- 2026-12-07: Started by Codex at the author's request. §3.1 matches in both copies. Backup: https://docs.google.com/document/d/14BfEtI0UZvEgUD4hZAdDmnCCEX7GmqHCZWNs5VVRrVU/edit. Checked source row count, field completeness, and CSV-reading behavior against manifest.json, ch3-v3.json and dataset.py.

- 2026-12-07: Completed. Updated three paragraphs in §3.1 and moved the file-reading details to Appendix B in both copies. Each of four replacements matched exactly once. Readback at revision AIABs5_5Hm0LttTWqUo5HyMZQnl9JhdAsZEswTFs_Q_HY7T3AloLn_cpkG2UwD2Ukdt2O3YYPgsQxN6YK1tK8cB_IAi5YElXRj2uB8BAoeI confirms all four passages. Native table count remains 11; Bảng 3.1 was not edited. Prose and source checks pass for changed content (manifest source_rows, ch3-v3 field completeness, dataset.load_raw/derive_salary, build_sal17_11c_split.extra_text). No code changes; no tests run. PDF export succeeded but visual pagination was not inspected.
- Structure check: Doc TOC and §1.10 agree on five chapter names and order. The current Doc body still has an empty Chapter 4 heading and no Chapter 5 body. Repo Chapter 1 still labels its structure section §1.9 and uses an older Chapter 3 name. These pre-existing differences are left for T25; only §3.1 and the moved Appendix B paragraphs are confirmed synchronized, not the entire manuscript.
- 2026-12-08: /kiem-tra-van chương 3, phần 1. Bảng 3.1 thêm `salary`, `salary_avg` (đủ 18 cột theo header VietJobs.csv); đoạn kể lại Bảng 3.1 rút thành câu trỏ 3.2.2/3.2.1; 86,6 % → 86,60 % (đo lại trên splits-sal17-11c). Ghi lên Doc bằng replaceAllText (mỗi chuỗi khớp 1 lần), đọc lại xác nhận; chép sang repo. Sao lưu Doc: 15MOd7KLWyaFz1KoBrJRPV2t68XrDadR23V3pgDAhMWs.
- 2026-12-08: /kiem-tra-van chương 3, phần 2 (mục 3.2), Doc và repo cùng sửa, đọc lại khớp. 3.2.1: bỏ "lỗi nhập liệu", bỏ đoạn lương cực trị (đã có ở 3.3.2). 3.2.2: tách đoạn thứ tự các bước; Bảng 3.2 dòng 7 trỏ Bảng 3.6; viết lại câu về rò rỉ; 3.4.3 ghi rõ phạm vi 10,65 % (tệp gốc). 3.2.3: Bảng 3.3 bỏ cột trùng "Tin có công bố lương"; giải thích χ² và PSI; "nhóm nghề khác"; bỏ câu suy đoán tin đăng lại.
  Ba câu đã rút khỏi 3.2.2, chờ đặt vào chương sau: (a) MAE dev mô hình chốt 3,4804 → 3,4878 khi bỏ 25 tin lộ lương → mục 4.7.1; (b) ảnh hưởng của 127 tin lộ trong train chưa đo → mục 5.2; (c) ext37k che bằng hàm chặt hơn, 1/6.161 tin còn thấy lương → mục 4.9.
- 2026-12-09: phần 3 (mục 3.3): trỏ mô hình đối chứng 2.4.1; 28.159 khoảng / 2.120 một mức (đo trên splits-sal17-11c); 2,07 triệu; giải thích skewness; 6,2 lần; viết lại câu mở 3.3.5; ô CNTT rút gọn, giải thích từ "nhà" sau bảng. Doc và repo khớp.
- 2026-12-09: phần 4 (mục 3.4.3): còn bốn thay đổi (bỏ 'so sánh năm bộ mã hóa', là thực nghiệm của Chương 4); bỏ '(mục 3.2.2)' lặp; Bảng 3.8 hàng Bộ mã hóa chỉ còn 'Trung bình bốn lớp ẩn cuối'. Doc và repo khớp.
- 2026-12-09: kiểm tra lại chương 3, sửa thêm: p khó do ngẫu nhiên; giải thích quy tắc IQR; 3.4.3 'hệ số lệch' thống nhất với 3.3.2; Bảng 3.8 α trỏ công thức 2.1; Bảng 3.4 tên ngành dễ đọc như Bảng 3.7. Doc và repo khớp. Danh mục hình/bảng trên Doc chưa sửa (không đọc được qua API), tác giả gõ lại.
