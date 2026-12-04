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
- [ ] Viết mốc probe v3 vào Doc: Bảng 4.4 (§4.2, tầng 2) thay số PhoBERT v2, và §4.7
- [ ] Chương 1 §1.2 và mục tiêu: bỏ bài toán `disclosed`, chỉ xét tin có công bố lương (viết vào Doc)
- [ ] §6.3: câu hạn chế về tin thiếu thông tin phụ, kèm số T30 (viết vào Doc)
- [ ] Báo tác giả: `data/processed/splits-sal17-11c/manifest.json` còn ghi số hàng của v2
      (số đúng ở `splits-sal17/build_meta.json`); tác giả quyết có sửa không

## Xong khi

Probe có dòng trong `04-results.md`; Chương 1 và §6.3 trong Doc khớp quyết định; không chương
nào còn nhắc `disclosed` như một bài toán của đề tài hay mô hình h100 như mô hình chốt.

## Nhật ký

| Date | Who | What |
|---|---|---|
| 2026-12-04 | Tác giả + Claude | Tạo task sau phiên grilling chốt mô hình. Sửa glossary, quy ước viết, nhật ký T23/T30/T32, viết ADR 0001 |
| 2026-12-04 | Claude | Encode dev trên Mac lỗi (MPS không có float64). Cache dev v3 CafeBERT (512, last4, cắt đoạn, masked) đã có sẵn trên desktop từ 2026-11-25, chép về Mac. `scripts/probe_embeddings.py` thêm `--last4 --chunked --family`. Probe trên `cpu`, `dev` 2.422 tin: `probe-cafebert-cat-sal17chunk` F1-macro 0,5943, acc 0,6606 (LogReg chưa hội tụ hẳn ở 1000 vòng); `probe-cafebert-sal-sal17chunk` MAE 4,20 triệu, R² log 0,536. Ghi `04-results.md`, workbook (872 lần chạy), `docs/06` §5.11, `00-tong-quan` |
