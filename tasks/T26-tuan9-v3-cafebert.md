# T26 — Tuần 9 làm lại trên dữ liệu sạch v3 bằng CafeBERT

Chốt qua phiên hỏi đáp 2026-11-30 với tác giả.

## Mục tiêu

Làm lại 3 yêu cầu của tab sheet "Tuần 9 - V2" (xem [T19](T19-tuan9-phan-tich.md)) trên
dữ liệu đã làm sạch `data/processed/splits-sal17-11c`. Kết quả ghi vào một tab mới,
"Tuần 9 - V3". Không so sánh với tab cũ.

## Quyết định đã chốt

- Mô hình: `dl-mtl-cafebert-rnn-sal17chunk-s42` (đa nhiệm, dev macro-F1 0.6320, MAE 3.51tr). Không train lại.
- Mốc so sánh: dev v3 (n = 2,422).
- Ext37K: bốc mới 1,000 tin có lương, seed cố định, chỉ chạy suy luận. Không đụng `test`.
- Yêu cầu 2: lớp "khác" nếu còn trên v3, nếu không thì lớp có F1 thấp nhất trên dev.
- Yêu cầu 3: lương ≥ 100tr, đo trên toàn bộ dữ liệu sạch v3.
- Rule 8 đổi: phân tích mô tả đo trên dữ liệu sau làm sạch (v3), không đo trên file thô. Việc vẽ lại các hình EDA cũ trong `docs/` là một task riêng, làm sau.

## Checklist

- [x] Sửa Rule 8 trong `AGENTS.md`
- [x] Bốc 1k Ext37K, chạy suy luận MTL-RNN v3
- [x] Yêu cầu 1: bảng số + 6 hình (CM, đường lương, MAE/sai số theo khoảng)
- [x] Yêu cầu 2: phân tích lớp bị nhầm
- [x] Yêu cầu 3: tứ phân vị lương ≥ 100tr + 2 hình
- [x] Tạo tab "Tuần 9 - V3", tải hình lên Drive, gắn `=IMAGE`
- [x] Tạo task đo lại EDA trong docs theo Rule 8 mới

## Nhật ký

- 2026-11-30: chốt kế hoạch với tác giả.
- 2026-11-30: Rule 8 sửa (v3 = 30.279 tin). Suy luận 1.000 tin ext37k (rút từ 2.814 tin có nhãn + lương, seed 20260826) trên CPU.
  Kết quả `artifacts/dl-mtl-cafebert-rnn-sal17chunk-s42/external_37k/sample1k/metrics_t26.json`:
  phân lớp ext macro-F1 0,6138 (dev v3 0,6320); lương ext MAE 7,14 tr, sai lệch TB −6,18 (dev 3,51, −1,33).
  Yêu cầu 2: dev v3 có 14 tin `nhóm_nghề_khác`, đúng 2/14. Yêu cầu 3: 71/30.279 tin ≥ 100 tr, Q1 105, trung vị 125, Q3 163,75.
  Hình ở `docs/figures/t26/` (`scripts/t26_ext37k_1k_v3.py`, `scripts/t26_tuan9_v3.py`).
- 2026-11-30: tab "Tuần 9 - V3" (sheetId 1149707758) tạo xong; 9 hình trên Drive, chia sẻ "ai có link".
