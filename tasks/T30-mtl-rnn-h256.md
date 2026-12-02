# T30 — MTL RNN CafeBERT v3 với hidden 256 / conv 64 (chẩn đoán)

Quyết định trong phiên grilling 2026-12-02 (tác giả "bắt đầu train", theo gợi ý Q8–Q12).

## Quyết định

1. **Một run:** `dl-mtl-cafebert-rnn-sal17chunk-h256-s42`. Giống hệt mô hình chốt
   `dl-mtl-cafebert-rnn-sal17chunk-s42` (v3, cắt đoạn, 11 cột, `last4`, cùng loss, 80 epoch, patience 12,
   seed 42), chỉ đổi `--hidden 100 → 256`, `--conv-channels 50 → 64` như CafeBERT cũ.
2. **Chỉ chẩn đoán:** không thay mô hình chốt (đã chọn trên dev trước khi mở test).
3. **Chấm `dev` và ext37k, không chấm `test`.**
4. **Máy:** Đợt 30 (RTX 5080), cùng lần thuê với T28.
5. Gộp phép thử: chấm lại dev v3 của mô hình chốt khi bỏ 8 trường phụ (chỉ 3 cột như ext37k).

## Checklist

- [ ] Encode cache token cắt đoạn CafeBERT (train + dev) trên máy
- [ ] Train run h256, có `metrics.json` + `best.pt` + `best_sal.pt`
- [ ] Chấm ext37k cho run h256
- [x] Phép thử dev bỏ 8 trường
- [ ] Kéo về Mac, ghi `04-results.md`, `docs/06` §5.10, file đợt 30

## Nhật ký

| Date | Who | What |
|---|---|---|
| 2026-12-02 | Claude | Tạo task; encode + train chạy trong tmux `t30` trên máy Đợt 30 từ 08:46 UTC |
| 2026-12-02 | Claude | Phép thử `scripts/t30_dev_3cot.py` (dev v3, 2.422 tin, bỏ 8 trường phụ): CafeBERT MTL RNN MAE 3,508 → 5,992, R² log 0,658 → −0,111, dự đoán/thật 0,950 → 0,682, F1 0,6320 → 0,6043; BamiBERT MAE 3,700 → 4,289, R² log 0,629 → 0,538, tỉ lệ 0,983 → 1,061. Log `logs/t30-dev3cot.txt` |
