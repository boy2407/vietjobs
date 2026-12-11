# Chạy trên vast.ai — theo dõi

Mỗi đợt thuê máy là **một file** trong thư mục này (AGENTS.md, Rule 14).
Script chạy nằm ở `scripts/vast_run_*.sh`; kết quả gốc nằm ở `artifacts/<run_id>/`.

| Đợt | File | Task | Script | Trạng thái |
|---|---|---|---|---|
| 1 | [dot-1-phobert-rnn.md](dot-1-phobert-rnn.md) | T8.14/T8.15 | `scripts/vast_run_rnn.sh` | xong |
| 2 | [dot-2-cafebert-rnn.md](dot-2-cafebert-rnn.md) | T8.16/T8.17 | `scripts/vast_run_cafe_rnn.sh` | xong |
| 3 | [dot-3-cafebert-mtl-rnn.md](dot-3-cafebert-mtl-rnn.md) | T4.1 | `scripts/vast_run_cafe_mtl.sh` | xong, chờ destroy |
| 4 | [dot-4-t11-encode-dense.md](dot-4-t11-encode-dense.md) | T11 encode + Dense, RNN, MTL (ViSoBERT/XLM-R 512, BamiBERT 1024) | `scripts/vast_run_t11_encode.sh` | xong, chờ destroy |
| 5 | [dot-5-t12-score-test.md](dot-5-t12-score-test.md) | T12.1b/c/d | `scripts/vast_run_t12_score.sh` (chưa viết) | XONG, CHỜ DESTROY |
| 6 | [dot-6-v8-salary.md](dot-6-v8-salary.md) | T15 | `scripts/vast_run_v8_salary.sh` | ĐANG CHẠY (đang đẩy dữ liệu) |
| 7 | [dot-7-cafebert-last4-encode.md](dot-7-cafebert-last4-encode.md) | chưa có ID — CafeBERT 512 trung bình 4 lớp cuối | `scripts/vast_run_cafe_last4.sh` | KHÔNG THUÊ — chuyển sang Colab |
| 8 | [dot-8-r2-xlmr-visobert.md](dot-8-r2-xlmr-visobert.md) | T16 — train lại XLM-R 512 + ViSoBERT RNN (`-r2`) | `scripts/vast_run_r2.sh xlmr visobert` | ĐANG CHẠY |
| 9 | [dot-9-r2-bamibert.md](dot-9-r2-bamibert.md) | T16 — train lại BamiBERT 1024 (`-r2`) | `scripts/vast_run_r2.sh bamibert` | ĐANG CHẠY |
| 10 | [dot-10-cafebert-rnn-cwls.md](dot-10-cafebert-rnn-cwls.md) | chưa có ID — CafeBERT 512 RNN, cw effective 0,999 + ls 0,05 | `scripts/vast_run_cafe_rnn_cwls.sh` | CHƯA THUÊ |
| 11 | [dot-11-last4-rnn-bamibert.md](dot-11-last4-rnn-bamibert.md) | chưa có ID — BamiBERT RNN last4 + cw + ls, cache pooled last4 | `scripts/vast_run_last4_rnn.sh bamibert 1024 32` | XONG, kết quả đã ở Mac (chờ destroy) |
| 12 | [dot-12-last4-rnn-xlmr-visobert.md](dot-12-last4-rnn-xlmr-visobert.md) | chưa có ID — XLM-R RNN last4 + cw + ls (ViSoBERT chuyển sang dot-14) | `scripts/vast_run_last4_rnn.sh` | ĐANG CHẠY |
| 13 | [dot-13-last4-rnn-cafebert-phobert.md](dot-13-last4-rnn-cafebert-phobert.md) | chưa có ID — CafeBERT + PhoBERT RNN last4 + cw + ls | `scripts/vast_run_last4_rnn.sh` | ĐANG CHẠY |
| 14 | [dot-14-last4-rnn-visobert.md](dot-14-last4-rnn-visobert.md) | chưa có ID — ViSoBERT RNN last4 + cw + ls, cache pooled last4 | `scripts/vast_run_last4_rnn.sh visobert 512 32` | ĐANG CHẠY |
| 15 | [dot-15-bert-last4-dense.md](dot-15-bert-last4-dense.md) | Toàn bộ BERT last4 encode + Dense (Category & Salary với Improved Loss) | `scripts/vast_run_dot5.sh` | đã xong |
| 16 | [dot-16-last4-dense-score.md](dot-16-last4-dense-score.md) | Hoàn thiện metric: ViSoBERT encode+train Dense; chấm Test/Ext37k Dense (CafeBERT, ViSoBERT) | `scripts/vast_run_dot16.sh` | CHỜ THUÊ |
| 17 | [dot-17-mtl-rnn-score-dense.md](dot-17-mtl-rnn-score-dense.md) | Huấn luyện 4 MTL RNN còn lại + Chấm điểm toàn diện Test & Ext37K (MTL RNN, MTL Dense, Salary Dense) | `scripts/vast_run_dot17.sh` | ĐÃ TẮT 2026-10-21 (CafeBERT xong + 30 Dense chấm lệch môi trường; BamiBERT dở dang) |
| 18 | [dot-18-visobert-mtl-rnn-3090.md](dot-18-visobert-mtl-rnn-3090.md) | T17 — ViSoBERT MTL RNN (tách từ Đợt 17; XLM-R hoãn) | `/workspace/run_one.sh vis` | ĐÃ TẮT 2026-10-21 (ViSoBERT xong; XLM-R dở dang) |
| 19 | [dot-19-xlmr-mtl-rnn-3090-huy.md](dot-19-xlmr-mtl-rnn-3090-huy.md) | T17 — XLM-R MTL RNN | `/workspace/run_one.sh xlm` | ĐÃ HỦY (lỗi ổ `/workspace` 10 GB, rồi destroy) |
| 20 | [dot-20-mtl-v2-train-cham.md](dot-20-mtl-v2-train-cham.md) | T17 — train lại 5 MTL RNN + 5 MTL Dense (loss mới) + 25 Salary Dense, chấm cùng máy | `scripts/vast_run_dot20.sh` | Dense XONG (3090, chờ destroy); RNN ĐANG CHẠY (4090) |
| 21 | [dot-21-phobert-xlmr-mtl-rnn-v2.md](dot-21-phobert-xlmr-mtl-rnn-v2.md) | T17 - PhoBERT and XLM-R MTL RNN `-v2` (combined loss), 1x 3090 Ti | `scripts/vast_run_dot20.sh rnn:phobert` / `rnn:xlmr` | PhoBERT done; XLM-R stopped at epoch 24, no result |
| 22 | [dot-22-xlmr-visobert-bamibert-mtl-rnn-v2.md](dot-22-xlmr-visobert-bamibert-mtl-rnn-v2.md) | T17 — 3 MTL RNN `-v2` cuối: XLM-R, ViSoBERT, BamiBERT | `scripts/vast_run_dot20.sh rnn:xlmr rnn:visobert rnn:bamibert` | ĐANG CHẠY |
| 23 | [dot-23-bamibert-mtl-rnn-v2.md](dot-23-bamibert-mtl-rnn-v2.md) | T18 — BamiBERT MTL RNN `-v2` (run cuối) | `scripts/vast_run_dot20.sh rnn:bamibert` | XONG (chờ destroy) |
| 24 | [dot-24-cham-test-sach.md](dot-24-cham-test-sach.md) | T21 — chấm test phần sạch mô hình chốt | `scripts/score_test_clean.py test` | xong, đã destroy |

Kinh nghiệm chung cho mọi đợt: [kinh-nghiem.md](kinh-nghiem.md).

## Lệnh dùng chung (thay PORT và IP)

```bash
ssh -p PORT root@IP
# kéo kết quả về Mac — rsync của macOS bị treo, dùng tar qua ssh, giữ cả best.pt
ssh -p PORT root@IP "cd /workspace/vietjobs && tar czf - artifacts/<run_glob> logs" | tar xzf - -C .
```

## Checklist trước khi destroy instance

1. Đủ mọi run của đợt có `metrics.json` + `history.jsonl` + log trên Mac.
2. `best.pt` của mọi run đã nằm trên Mac (Đợt 2 mất 5 file vì bỏ qua bước này) và `torch.load` mở được từng file (Đợt 5 gặp một `best.pt` bị cắt khi kéo về).
3. Bảng của file đợt đã điền số từ `metrics.json`.
| 25 | [dot-25-t22-dense.md](dot-25-t22-dense.md) | T22 — CafeBERT 512 Dense R0–R4 (lọc xung đột, cột mới, lặp tin) | `train_dl.py` qua ssh | KHÔNG DÙNG — chạy trên Mac, chờ destroy |
| 26 | [dot-26-t22-r6l4.md](dot-26-t22-r6l4.md) | T22 — R6-L4: CafeBERT last4 Dense lương, một text + 6 trường | `scripts/vast_run_t22_r6l4.sh` | ĐÃ KÉO VỀ, chờ destroy |
| 27 | [dot-27-t22-r6-rnn.md](dot-27-t22-r6-rnn.md) | T22 — R6-RNN: BiGRU-LSTM-CNN lương, một text + 6 trường, 5 encoder, seed 42 | `scripts/vast_run_t22_r6rnn.sh` | ĐÃ DỪNG (bỏ R6), chờ destroy |
| 28 | [dot-28-t23-train-lai.md](dot-28-t23-train-lai.md) | T23 — 6 cấu trúc last4 × 5 encoder trên `splits-sal17-11c` (90 run) | `scripts/vast_run_t23.sh` | KHÔNG THUÊ — chạy trên desktop Windows |
| 29 | [dot-29-t23-bamibert-rnn-chunk.md](dot-29-t23-bamibert-rnn-chunk.md) | T23 — BamiBERT RNN cắt đoạn (cat, sal, MTL), seed 42 | `scripts/vast_run_t23.sh rnn:bamibert` | XONG, đã destroy |
| 30 | [dot-30-t28-cham-test.md](dot-30-t28-cham-test.md) | T28 — chấm `test` + ext37k cho 90 run v3 | `scripts/score_t28.py`, `scripts/score_t23_mtl_rnn.py` | XONG, kết quả ở Mac, chờ destroy |
| 31 | [dot-31-t32-mtl-rnn-h256.md](dot-31-t32-mtl-rnn-h256.md) | T32 — MTL RNN h256 / conv 64, 4 encoder (phobert, xlmr, visobert, bamibert) | `scripts/vast_run_t32.sh` | MẤT MÁY (ssh đóng từ 03:47 UTC), không có kết quả |
| 32 | [dot-32-t32-mtl-rnn-h256-2gpu.md](dot-32-t32-mtl-rnn-h256-2gpu.md) | T32 — PhoBERT (train lại), ViSoBERT, BamiBERT; 2 GPU song song | `scripts/vast_run_t32.sh` | XONG 2026-12-03 (4 run, gồm XLM-R), kết quả ở Mac, đã tắt |
| 33 | [dot-33-t29-cham-train.md](dot-33-t29-cham-train.md) | 047 — chấm mô hình chốt trên `train` (độ lệch, phương sai) | `scripts/score_train_mtl.py` | XONG, kết quả ở Mac, chờ destroy |
