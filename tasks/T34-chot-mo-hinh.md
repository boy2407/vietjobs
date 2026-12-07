# T34 — Chốt mô hình cho đề tài và các việc kéo theo

Trạng thái: **doing** · Người làm: Claude (main session) · Cập nhật: 2026-12-04

## Mục tiêu

Phiên grilling 2026-12-04 chốt mô hình và phạm vi đề tài
([ADR 0001](../docs/adr/0001-mo-hinh-chot.md)). Sheet này giữ các việc còn lại để báo cáo
khớp với quyết định đó.

## Quyết định (tác giả, 2026-12-04)

1. Chỉ dữ liệu v3 (`splits-sal17-11c`). Đề tài còn hai bài toán: phân loại nghề, ước lượng lương.
   Bỏ bài toán `disclosed`.
2. Mô hình chốt: `dl-mtl-cafebert-rnn-sal17chunk-h256-s42`. Chọn trên dev; chênh dưới 0,008
   macro-F1 là hòa; khi hòa chọn mô hình đơn giản hơn.
3. Báo cáo chỉ ghi điểm `test` của mô hình chốt. ext37k để nêu giới hạn.
4. Đầu vào là văn bản một tin. Mức tụt khi tin thiếu thông tin phụ (T30) ghi ở §6.3.
5. Không chạy thêm seed cho mô hình chốt.

## Checklist

- [x] `GLOSSARY.md`: Mô hình chốt là bản h256
- [x] `docs/bao-cao/quy-uoc-viet.md`: lý do chọn, phạm vi, cách ghi test
- [x] Ghi quyết định vào nhật ký T23-train, T30, T32
- [x] `docs/adr/0001-mo-hinh-chot.md`
- [x] Linear probe CafeBERT trên v3, phân loại và lương (Rule 12; CPU): F1-macro 0,5943,
      MAE 4,20 triệu (`docs/06` §5.11)
- [x] Cập nhật bản repo Chương 1 theo mô hình h256, số liệu dev và quy tắc hòa 0,008
- [ ] Bổ sung lý do chọn mô hình chốt vào Chương 1 của Google Doc; chờ Google Docs editor connector
- [ ] Viết mốc probe v3 vào Doc ở §4.7.3 (mục lục T25) khi viết cả §4.7 — bản nháp ở dưới.
      Doc hiện chưa có §4.7 (Chương 4 chỉ có §4.6); tác giả chọn chờ (2026-12-04)
- [ ] Doc Phụ lục B: lệnh train còn bản h100 (`--hidden 100 --conv-channels 50`,
      run-id `...-sal17chunk-s42`) → đổi sang h256 / c64, run-id `...-sal17chunk-h256-s42`;
      dòng `⛔ (T23.11)` thay bằng lệnh chấm test thật
- [ ] Mục lục T25 §4.2.2 ghi "Đầu RNN (h=100, c=50)" → h=256, c=64 khi viết §4.2
- [ ] Chương 1 §1.2 và mục tiêu: bỏ bài toán `disclosed`, chỉ xét tin có công bố lương (viết vào Doc)
- [ ] §6.3: câu hạn chế về tin thiếu thông tin phụ, kèm số T30 (viết vào Doc)
- [ ] Báo tác giả: `data/processed/splits-sal17-11c/manifest.json` còn ghi số hàng của v2
      (số đúng ở `splits-sal17/build_meta.json`); tác giả quyết có sửa không

## Xong khi

Probe có dòng trong `04-results.md`; Chương 1 và §6.3 trong Doc khớp quyết định; không chương
nào còn nhắc `disclosed` như một bài toán của đề tài hay mô hình h100 như mô hình chốt.

## Bản nháp §4.7.3 — Đối chiếu với các mốc cơ sở

Bảng 4.x so sánh mô hình chốt với hai mốc trên cùng tập dev v3 (2.422 tin). Mốc không dùng mô
hình luôn đoán lớp đa số cho bài phân loại, và đoán trung vị lương của train cho bài lương. Mốc
dò tuyến tính đặt một mô hình tuyến tính lên đúng vectơ CafeBERT mà mô hình chốt đọc: hồi quy
logistic cho ngành, hồi quy Ridge cho lương.

| Mốc | macro-F1 | MAE (triệu đồng) |
|---|---|---|
| Không dùng mô hình | 0,0203 | 5,586 |
| Dò tuyến tính | 0,5943 | 4,20 |
| Mô hình chốt | 0,6425 | 3,480 |

Mô hình chốt hơn phép dò tuyến tính 0,0482 macro-F1 và giảm MAE 0,72 triệu đồng. Như vậy phần
thân RNN đa nhiệm có đóng góp riêng, ngoài phần đóng góp của vectơ bộ mã hóa.

Nguồn số liệu: `artifacts/eda/floors-sal17-11c.json` (`category_majority`,
`salary_global_median`); dòng `probe-cafebert-cat-sal17chunk`, `probe-cafebert-sal-sal17chunk`
trong `docs/04-results.md`; `artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/metrics.json`.
Trước khi ghi vào Doc: chạy `/kiem-tra-van` và `/kiem-tra-chinh-xac` (quy-uoc-viet §1).

## Nhật ký

| Date | Who | What |
|---|---|---|
| 2026-12-04 | Tác giả + Claude | Tạo task sau phiên grilling chốt mô hình. Sửa glossary, quy ước viết, nhật ký T23/T30/T32, viết ADR 0001 |
| 2026-12-04 | Claude | Encode dev trên Mac lỗi (MPS không có float64). Cache dev v3 CafeBERT (512, last4, cắt đoạn, masked) đã có sẵn trên desktop từ 2026-11-25, chép về Mac. `scripts/probe_embeddings.py` thêm `--last4 --chunked --family`. Probe trên `cpu`, `dev` 2.422 tin: `probe-cafebert-cat-sal17chunk` F1-macro 0,5943, acc 0,6606 (LogReg chưa hội tụ hẳn ở 1000 vòng); `probe-cafebert-sal-sal17chunk` MAE 4,20 triệu, R² log 0,536. Ghi `04-results.md`, workbook (872 lần chạy), `docs/06` §5.11, `00-tong-quan` |
| 2026-12-04 | Tác giả + Claude | Doc chưa có §4.7; tác giả chọn giữ bản nháp §4.7.3 trong sheet này, chèn khi viết cả §4.7. Ghi thêm hai chỗ Doc còn mô hình h100 (Phụ lục B, mục lục §4.2.2) |
