# 045 — Kiểm tra độ chính xác Chương 4 và Chương 5 (Google Doc) so với mã nguồn và kết quả chạy

**Status:** done · **Assignee:** Claude (main session) · **Updated:** 2026-12-10

## Goal
Chạy `/kiem-tra-chinh-xac` trên Chương 4 và Chương 5 của Doc: mỗi khẳng định được dò về dòng mã, `config.json`,
`metrics.json`, tệp EDA hoặc dòng `04-results.md`. Chỉ đọc, chưa sửa chương.

## Checklist
- [x] Xuất Doc (`text/plain`), cắt Chương 4 và Chương 5
- [x] Đối chiếu 109 khẳng định
- [x] Tác giả duyệt: sửa 34, 40, 81, 98; giữ nguyên 92
- [x] Sửa repo và Doc, đối chiếu Rule 15 cho bốn câu

## Done when
Năm điểm Sai / Không có nguồn đã được sửa hoặc tác giả quyết giữ, và repo khớp Doc.

## Kết quả (2026-12-10)
109 khẳng định: 104 khớp, 4 sai, 0 không thuộc v3, 1 không có nguồn.

| # | Mục | Nội dung báo cáo | Nguồn | Kết luận | Sửa thành |
|---|---|---|---|---|---|
| 34 | 4.3 | Đầu Dense mỗi lần chạy mất 6–22 giây | `seconds` trong 150 `metrics.json` Dense: đơn nhiệm 4,7–16,6 s; đa nhiệm 10,5–30,8 s | Sai | "4,7–31 giây" (hoặc tách đơn nhiệm / đa nhiệm) |
| 40 | 4.4.4 | PhoBERT mất 21,4 % token train (Bảng 3.5) | Bảng 3.5 của Doc ghi giữ 78,4 % (mất 21,6 %), theo `token_lengths-sal17-11c-5enc.json` (0,7842). Số 21,4 % đến từ `token_lengths-sal17-11c.json` (0,7856) | Sai (lệch bảng được dẫn) | 21,6 % |
| 81 | 4.10 | Phần tăng ở bài toán lương lớn hơn ở bài toán ngành | Bảng 4.7: macro-F1 tăng tương đối 1,7–6,9 %, MAE giảm tương đối 12,0–18,0 %; không nơi nào ghi phép so này | Không có nguồn | Nêu mức tương đối, hoặc bỏ vế so sánh |
| 92 | Bảng 5.1 (2) | CafeBERT cao nhất với cả đầu Dense và đầu RNN | Đúng cho macro-F1. Với lương: Dense cắt đoạn PhoBERT 4,087 < CafeBERT 4,103; RNN đơn nhiệm PhoBERT 3,540, CafeBERT 3,610 đứng thứ 4/5 | Sai | "CafeBERT có macro-F1 cao nhất với cả đầu Dense và đầu RNN" |
| 98 | 5.2 | Tiêu đề bốn ngành lớn du lịch, kinh doanh, sản xuất, logistics đều dẫn đầu bằng "nhân viên" | Bảng 3.6: kinh doanh – bán hàng dẫn đầu là "kinh doanh", "nhân viên" thứ hai; §3.3.6 viết "dẫn đầu hoặc gần đầu" | Sai | "đều có 'nhân viên' ở đầu hoặc gần đầu" |

Các khẳng định khớp và nguồn của từng khẳng định: xem bảng đầy đủ trong phiên 2026-12-10.

## Cảnh báo ngoài chương
- Bảng 4.2 khớp `artifacts/eda/salary-bin-weights-train-v3.json` (977/3.202/…/269). Nhưng `train.csv` hiện có của
  `splits-sal17-11c` (chép về 2026-12-07, T27) cho 846/3.333/8.684/4.563/3.050/1.056/269 cùng hàm và cạnh khoảng.
  Số dòng (21.801) và dev khớp; nhãn lương train hai bản khác nhau. Cần xác minh bản nào đã dùng khi huấn luyện.
- Danh mục bảng ở phần đầu Doc còn theo cấu trúc cũ (Bảng 4.1 "Các độ đo đánh giá", Bảng 5.1–5.17).
- Phụ lục B in lệnh của run `dl-mtl-cafebert-rnn-sal17chunk-s42` (`--hidden 100 --conv-channels 50`), không phải mô hình chốt `-h256-s42`.

## Log
- 2026-12-10: Kiểm tra Chương 4, 5 trên Doc. Đọc `config.json`, `metrics.json`, `metrics_test.json`, `history.jsonl` của mô hình chốt và 180 run v3; tính lại số tham số từ `heads.py`, F1 từng ngành từ `predictions_dev.parquet`, trung bình ± độ lệch chuẩn 5 seed. 109 khẳng định, 5 điểm cần sửa. Chưa sửa Doc.
- 2026-12-10: Tác giả chốt sửa 34, 40, 81, 98 và giữ nguyên 92. Sửa trong `05-chuong-4-thuc-nghiem.md`, `06-chuong-5-he-thong.md` và Doc (`replaceAllText`, mỗi chuỗi đổi đúng 1 lần). Xuất lại Doc và so với bản trước: bốn câu đổi đúng như repo. Bản xuất mới có thêm nội dung mục 4.8.3 do người khác ghi trong lúc đó; chưa kiểm tra phần này.
