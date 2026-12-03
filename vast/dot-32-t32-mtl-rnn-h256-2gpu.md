# Đợt 32 — T32: MTL RNN h256 / conv 64, 2 GPU song song

**Task:** T32 ([tasks/T32-mtl-rnn-h256-4enc.md](../tasks/T32-mtl-rnn-h256-4enc.md)). Thay Đợt 31 (mất máy).
**Script:** `scripts/vast_run_t32.sh`, hai bản song song, mỗi bản một GPU, một `TMP`, một `LOG`.
**Trạng thái:** XONG 2026-12-03 (train 05:00–12:05 UTC, test XLM-R chấm 12:45 UTC); kết quả đủ trên Mac, chờ tác giả destroy.

**Máy thuê:** m:156126 (China, host 623333, instance 63805745), 2× RTX 5070 Ti 16 GB (băng thông VRAM báo 342,6 GB/s, DLPerf 56,8 — thấp bất thường),
AMD EPYC 7452 (32/128 luồng), RAM 64 GB (container giới hạn 120 GB), PCIe 4.0 x16 (27 GB/s), NVMe, đĩa 150 GB, $0,335/giờ. Cùng CPU với Đợt 31
(PhoBERT 140 s/epoch trên RTX 5080; đo trên máy này: PhoBERT 155,5 s, BamiBERT 204,4 s, XLM-R 194,2 s, ViSoBERT 196,5 s mỗi epoch, tính từ epoch 2). Đo tốc độ sau 2–3 epoch; chậm hơn rõ (> ~200 s/epoch) thì báo tác giả đổi máy.

## Phân việc

| GPU | Encoder | Lệnh |
|---|---|---|
| 0 | phobert → visobert | `CUDA_VISIBLE_DEVICES=0 TMP=/workspace/tmp32a LOG=logs/t32-gpu0.txt bash scripts/vast_run_t32.sh phobert visobert` |
| 1 | bamibert | `CUDA_VISIBLE_DEVICES=1 TMP=/workspace/tmp32b LOG=logs/t32-gpu1.txt bash scripts/vast_run_t32.sh bamibert` |
| 1 | xlmr (tmux `t32c`, chờ dòng `=== XONG T32: bamibert` trong `logs/t32-gpu1.txt`) | `CUDA_VISIBLE_DEVICES=1 TMP=/workspace/tmp32b LOG=logs/t32-gpu1.txt bash scripts/vast_run_t32.sh xlmr` |

ViSoBERT và XLM-R cùng `max-len` 512: từ 05:12 UTC lệnh xoá cache lọc theo tên encoder (bản GPU 0 đang chạy vẫn dùng mẫu cũ `*masked-len512`, nhưng `train_mtl` đã mở memmap từ đầu nên xoá tên tệp không làm hỏng run đang chạy).

## Bước

| Bước | Việc | Trạng thái |
|---|---|---|
| 1 | Kiểm máy: `nvidia-smi`, `df -h / /workspace`, `free -g`, torch + CUDA | xong: 2× 5070 Ti 16 GB rảnh, đĩa `/` 150 GB (dùng 434 MB), CUDA có |
| 2 | Tải lên, venv, `pytest -q`, ghi phiên bản thư viện vào đây | xong: `/venv/main` Python 3.12, torch 2.14.1+cu132, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, transformers 4.46.3, pyarrow 26.0.1, scipy 1.18.1, sentencepiece 0.2.3, protobuf 7.36.2, underthesea 9.5.0, pyvi 0.1.1; `pip install -e . --no-deps`; pip qua mirror Aliyun; pytest 225 passed, 17 skipped |
| 3 | Hai tmux `t32a`, `t32b` | chạy từ 05:00 UTC 2026-12-03; HuggingFace tải trực tiếp được (không cần mirror) |
| 4 | Mỗi run xong: kéo về Mac ngay, `torch.load` `best.pt` + `best_sal.pt` | xong: 4 run kéo về Mac, `torch.load` `best.pt` + `best_sal.pt` OK, `config.json` chỉ khác `hidden`, `conv_channels`, `run_id` so với run h100 |
| 5 | Tác giả chấm `test` (`scripts/t30_test.py`, tác giả gõ), kéo `metrics_test.json` | xong: tác giả chấm test PhoBERT, BamiBERT, ViSoBERT, XLM-R trên GPU 0; `metrics_test.json` về Mac, dòng `-test` ghi vào `04-results.md` |
| 6 | Checklist `vast/README.md` → báo tác giả destroy | chờ tác giả destroy (checklist mục 1–3 đạt; còn thiếu dev bỏ 8 trường vì máy không có `splits-sal17/dev.csv`) |

## Run (seed 42; số từ `metrics.json`, `external_37k/metrics.json`)

| Run | GPU | Dev F1 | Dev MAE | Epoch tốt nhất (F1 / MAE) | Ext37k F1 strict | Ext37k MAE | Thời gian |
|---|---|---|---|---|---|---|---|
| dl-mtl-phobert-rnn-sal17chunk-h256-s42 | 0 | 0,6380 | 3,510 | 31 / 75 (chạy 80) | 0,6049 | 5,140 | 3,46 giờ |
| dl-mtl-visobert-rnn-sal17chunk-h256-s42 | 0 | 0,6117 | 3,667 | 15 / 23 (chạy 35) | 0,6057 | 5,370 | 1,91 giờ |
| dl-mtl-bamibert-rnn-sal17chunk-h256-s42 | 1 | 0,6420 | 3,510 | 15 / 55 (chạy 67) | 0,6823 | 6,115 | 3,81 giờ |
| dl-mtl-xlmr-rnn-sal17chunk-h256-s42 | 1 | 0,6381 | 3,598 | 21 / 41 (chạy 53) | 0,6342 | 5,301 | 2,86 giờ |
