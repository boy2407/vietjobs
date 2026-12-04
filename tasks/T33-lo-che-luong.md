# T33 — Lỗ hổng che lương trên v3 và ext37k

Trạng thái: **done (chọn (a): ghi hạn chế)** · Người làm: Claude (main session) · Cập nhật: 2026-12-04

## Mục tiêu

Ghi lại lỗ hổng của `vitext.mask_salary` (đường train) đã đo, để quyết sau:
ghi thành hạn chế trong báo cáo, hay sửa hàm che rồi train lại.

## Đã đo (2026-12-04)

Phạm vi: `splits-sal17-11c`, `build_text(task=salary, segmented=False)`, chữ thường.
Một tin "lộ" khi văn bản đã che vẫn chứa mức lương nhãn của chính tin đó.

| Tập | n | Tin lộ | Số nhóm nghìn không đơn vị (`8.000.000`) | Dạng m/k (`12m`, `4m`) |
|---|---|---|---|---|
| train | 21.801 | 127 | 95 | 32 |
| dev | 2.422 | 25 | 15 | 10 |
| test | 6.056 | 36 | 26 | 10 |
| **Tổng v3** | **30.279** | **188 (0,62 %)** | 136 | 52 |

Nguồn: `artifacts/eda/mask-leak-v3.json`.

- **Ảnh hưởng lên dev** (mô hình chốt `dl-mtl-cafebert-rnn-sal17chunk-h256-s42`):
  MAE cả dev 3,4804; bỏ 25 tin lộ 3,4878; riêng 25 tin lộ 2,7749.
  Chênh 0,007 triệu, nhỏ hơn khoảng dao động giữa các seed và giữa các encoder.
  Nguồn: `artifacts/eda/mask-leak-impact-dev.json`.
  Ảnh hưởng phía train (mô hình học lối tắt từ 127 tin) **chưa đo**.
- **ext37k**: che bằng `external.mask_salary_strict` (chặt hơn, lặp đến khi
  `extract_salary` không đọc ra gì) → chỉ 1/6.161 tin còn lộ. Tin nào cũng chứa
  `<SALARY>`, trong khi v3 chỉ 3.940/30.279 tin có. MAE cao trên ext37k chủ yếu do
  văn bản ext37k chỉ có 3 cột (T30), không do che lương.
  Nguồn: `artifacts/eda/mask-leak-ext37k.json`.
- **Lệch Rule 4**: train và ext37k đi hai hàm che khác nhau.

Script đo nằm ở scratchpad phiên làm việc, chưa đưa vào `scripts/`.

## Việc còn lại

- [x] Tác giả chọn (a), 2026-12-04: (a) ghi hạn chế trong nháp 3.2.3 (`T29-nhap-chuong-3.md`, thay câu
      "0 tin còn con số kèm đồng hoặc USD"), hoặc (b) sửa `mask_salary` (dùng chung
      `mask_salary_strict`), thêm test, dựng lại cột `*_masked`, train lại — làm mất hiệu
      lực mọi số v3 hiện có.
- [ ] ~~Nếu (b):~~ không làm. đưa script đo vào `scripts/`, chạy lại, cập nhật Rule 3 / `test_no_leak.py`.

## Tiêu chí xong

Lựa chọn (a) hoặc (b) được ghi và thực hiện; số trong báo cáo khớp nguồn ở trên.

## Nhật ký

- 2026-12-04: đo lỗ hổng trên v3, ảnh hưởng dev, và ext37k (log chi tiết trong
  `T29-khai-niem-khoa-hoc.md`, commit `03cd612`, `4bec414`). Tác giả bảo ghi lại, chưa sửa.
- 2026-12-04: tác giả chọn (a). Đã ghi hạn chế vào 3.2.3 và sửa mục 2 của 3.4.3 trong
  `T29-nhap-chuong-3.md`, thêm nguồn số liệu. Mã che lương giữ nguyên.
