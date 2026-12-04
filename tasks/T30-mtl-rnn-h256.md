# T30 — MTL RNN CafeBERT v3 với hidden 256 / conv 64 (chẩn đoán)

Quyết định trong phiên grilling 2026-12-02 (tác giả "bắt đầu train", theo gợi ý Q8–Q12).

## Quyết định

1. **Một run:** `dl-mtl-cafebert-rnn-sal17chunk-h256-s42`. Giống hệt mô hình chốt
   `dl-mtl-cafebert-rnn-sal17chunk-s42` (v3, cắt đoạn, 11 cột, `last4`, cùng loss, 80 epoch, patience 12,
   seed 42), chỉ đổi `--hidden 100 → 256`, `--conv-channels 50 → 64` như CafeBERT cũ.
2. **Chỉ chẩn đoán:** không thay mô hình chốt (đã chọn trên dev trước khi mở test).
   Đổi 2026-12-04: run này thành mô hình chốt ([ADR 0001](../docs/adr/0001-mo-hinh-chot.md)).
3. **Chấm `dev` và ext37k, không chấm `test`.** Đổi 2026-12-02: tác giả yêu cầu chấm `test` một lần sau khi xem ext37k (test-informed).
4. **Máy:** Đợt 30 (RTX 5080), cùng lần thuê với T28.
5. Gộp phép thử: chấm lại dev v3 của mô hình chốt khi bỏ 8 trường phụ (chỉ 3 cột như ext37k).

## Checklist

- [x] Encode cache token cắt đoạn CafeBERT (train + dev) trên máy
- [x] Train run h256, có `metrics.json` + `best.pt` + `best_sal.pt`
- [x] Chấm ext37k cho run h256
- [x] Phép thử dev bỏ 8 trường
- [x] Kéo về Mac, ghi `04-results.md`, file đợt 30
- [ ] `docs/06` §5.10 (chờ tác giả)

## Nhật ký

| Date | Who | What |
|---|---|---|
| 2026-12-02 | Claude | Tạo task; encode + train chạy trong tmux `t30` trên máy Đợt 30 từ 08:46 UTC |
| 2026-12-02 | Claude | Phép thử `scripts/t30_dev_3cot.py` (dev v3, 2.422 tin, bỏ 8 trường phụ): CafeBERT MTL RNN MAE 3,508 → 5,992, R² log 0,658 → −0,111, dự đoán/thật 0,950 → 0,682, F1 0,6320 → 0,6043; BamiBERT MAE 3,700 → 4,289, R² log 0,629 → 0,538, tỉ lệ 0,983 → 1,061. Log `logs/t30-dev3cot.txt` |
| 2026-12-02 | Claude | Run xong 12:28 UTC, 80/80 epoch (dừng sớm cần cả hai nhánh cùng không cải thiện; MAE còn giảm ở epoch 78). `config.json` chỉ khác mô hình chốt ở `hidden`, `conv_channels`. Dev: F1 0,6425 (epoch 19), MAE 3,480, R² log 0,667 (epoch 78). Ext37k (`scripts/t30_ext37k.py`, cổng dev KHỚP): F1 strict 0,6291, MAE 5,994, R² log 0,093, ρ 0,646, lệch TB −4,417, dự đoán/thật 0,799. Dev bỏ 8 trường: MAE 3,480 → 5,046, R² log 0,667 → 0,234, tỉ lệ 0,997 → 0,763, F1 0,6425 → 0,6234. Log `logs/t30-ext.txt`, `logs/t30-dev3cot-h256.txt` |
| 2026-12-02 | Tác giả + Claude | Tác giả chạy `scripts/t30_test.py` (cổng dev KHỚP). Test 6.056 tin: F1 0,6262, MAE 3,847, R² log 0,642 (chốt h100: 0,6174, 3,932, 0,617). Test-informed, không dùng để chọn lại |
| 2026-12-04 | Tác giả + Claude | Phiên grilling chốt mô hình: mô hình chốt đổi từ h100 `dl-mtl-cafebert-rnn-sal17chunk-s42` sang h256 `dl-mtl-cafebert-rnn-sal17chunk-h256-s42` (cao nhất trên dev: F1 0,6425, MAE 3,480). Bản h256 được chạy sau khi test của h100 đã mở; số test của nó là test-informed. Xem [ADR 0001](../docs/adr/0001-mo-hinh-chot.md), task [T34](T34-chot-mo-hinh.md) |
