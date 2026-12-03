# Đợt 32 — T32: MTL RNN h256 / conv 64, 2 GPU song song

**Task:** T32 ([tasks/T32-mtl-rnn-h256-4enc.md](../tasks/T32-mtl-rnn-h256-4enc.md)). Thay Đợt 31 (mất máy).
**Script:** `scripts/vast_run_t32.sh`, hai bản song song, mỗi bản một GPU, một `TMP`, một `LOG`.
**Trạng thái:** ĐÃ THUÊ, ssh `-p 58319 root@142.252.100.103`; cài xong, pytest xanh, train từ 05:00 UTC.

**Máy thuê:** m:156126 (China, host 623333, instance 63805745), 2× RTX 5070 Ti 16 GB (băng thông VRAM báo 342,6 GB/s, DLPerf 56,8 — thấp bất thường),
AMD EPYC 7452 (32/128 luồng), RAM 64 GB (container giới hạn 120 GB), PCIe 4.0 x16 (27 GB/s), NVMe, đĩa 150 GB, $0,335/giờ. Cùng CPU với Đợt 31
(PhoBERT 140 s/epoch trên RTX 5080). Đo tốc độ sau 2–3 epoch; chậm hơn rõ (> ~200 s/epoch) thì báo tác giả đổi máy.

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
| 4 | Mỗi run xong: kéo về Mac ngay, `torch.load` `best.pt` + `best_sal.pt` | chưa |
| 5 | Tác giả chấm `test` (`scripts/t30_test.py`, tác giả gõ), kéo `metrics_test.json` | chưa |
| 6 | Checklist `vast/README.md` → báo tác giả destroy | chưa |

## Run (seed 42; số từ `metrics.json`, `external_37k/metrics.json`)

| Run | GPU | Dev F1 | Dev MAE | Epoch tốt nhất (F1 / MAE) | Ext37k F1 strict | Ext37k MAE | Thời gian |
|---|---|---|---|---|---|---|---|
| dl-mtl-phobert-rnn-sal17chunk-h256-s42 | 0 | | | | | | |
| dl-mtl-visobert-rnn-sal17chunk-h256-s42 | 0 | | | | | | |
| dl-mtl-bamibert-rnn-sal17chunk-h256-s42 | 1 | | | | | | |
| dl-mtl-xlmr-rnn-sal17chunk-h256-s42 | 1 | | | | | | |
