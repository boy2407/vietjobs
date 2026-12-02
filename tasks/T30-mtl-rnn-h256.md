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
- [ ] Phép thử dev bỏ 8 trường
- [ ] Kéo về Mac, ghi `04-results.md`, `docs/06` §5.10, file đợt 30

## Nhật ký

| Date | Who | What |
|---|---|---|
| 2026-12-02 | Claude | Tạo task; encode + train chạy trong tmux `t30` trên máy Đợt 30 từ 08:46 UTC |
