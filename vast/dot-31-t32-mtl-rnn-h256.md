# Đợt 31 — T32: MTL RNN h256 / conv 64 cho 4 encoder

**Task:** T32 ([tasks/T32-mtl-rnn-h256-4enc.md](../tasks/T32-mtl-rnn-h256-4enc.md)).
**Script:** `scripts/vast_run_t32.sh` (encode cắt đoạn → train MTL RNN → ext37k → dev bỏ 8 trường, từng encoder).
**Trạng thái:** MẤT MÁY — ssh bị đóng từ sau 03:47 UTC 2026-12-03, không vào lại được; không kéo được gì về Mac. Chuyển sang Đợt 32.

**Máy cần:** đĩa ≥ 150 GB. Tham chiếu: CafeBERT h256 mất 3 giờ 32 phút trên RTX 5080 (Đợt 30);
BamiBERT max-len 1024 lâu hơn. Tác giả thuê.

**Máy thuê:** 1× RTX 5080 16 GB (driver 595.99.02, capability 12.0, PCIe 4.0 x16), AMD EPYC 7452 (128 luồng),
giới hạn RAM container 85 GB, ổ `/workspace` 100 GB (tác giả chấp nhận dưới mức 150 GB). `ssh -p 59472 root@142.252.100.103`.
Thư viện: Python 3.12.3, torch 2.14.1+cu132, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, transformers 4.46.3,
scipy 1.18.1, pyarrow 26.0.1, underthesea 9.5.0. `pytest -q`: 225 passed, 17 skipped.

**Thiếu:** `data/processed/splits-sal17/dev.csv` không có trên Mac này, chưa tải lên → bước dev bỏ 8 trường sẽ lỗi, chạy lại khi có file.

## File tải lên

- `src/`, `scripts/`, `tests/`, `resources/`, `requirements-dl.txt`, `pyproject.toml`, `docs/04-results.md`
- `data/processed/manifest.json`, `data/processed/splits-sal17-11c/` (train, dev, test, manifest; `test.csv` chỉ đọc)
- `data/processed/splits-sal17/dev.csv` (dev bỏ 8 trường)
- `data/external/vietjobs37k/ext37k-sal.csv`, `crosswalk_60_to_16.json`
- `artifacts/dl-mtl-{phobert,xlmr,visobert,bamibert}-rnn-sal17chunk-s42/config.json` (diff cấu hình)

## Lệnh (thay PORT, IP)

```bash
# tải lên
tar czf - src scripts tests resources requirements-dl.txt pyproject.toml docs/04-results.md \
  data/processed/manifest.json data/processed/splits-sal17-11c data/processed/splits-sal17/dev.csv \
  data/external/vietjobs37k/ext37k-sal.csv data/external/vietjobs37k/crosswalk_60_to_16.json \
  artifacts/dl-mtl-{phobert,xlmr,visobert,bamibert}-rnn-sal17chunk-s42/config.json \
  | ssh -p PORT root@IP 'mkdir -p /workspace/vietjobs && cd /workspace/vietjobs && tar xzf -'

# trên máy, trong tmux t32
cd /workspace/vietjobs && bash scripts/vast_run_t32.sh 2>&1 | tee -a logs/t32.txt

# kéo về
ssh -p PORT root@IP "cd /workspace/vietjobs && tar czf - artifacts/dl-mtl-*-rnn-sal17chunk-h256-s42 logs" | tar xzf - -C .
```

## Bước

| Bước | Việc | Trạng thái |
|---|---|---|
| 1 | Thuê máy; kiểm `nvidia-smi`, `df -h / /workspace`, `free -g` | xong |
| 2 | venv, `pytest -q`, ghi phiên bản thư viện vào đây | xong |
| 3 | Tải lên (263 MB, thiếu `splits-sal17/dev.csv`) | xong |
| 4 | `vast_run_t32.sh` trong tmux `t32`: phobert → visobert → bamibert (xlmr chuyển sang desktop, 02:25 UTC dừng sau epoch 22 rồi chạy lại `vast_run_t32.sh phobert visobert bamibert`; PhoBERT chạy tiếp từ epoch 23 bằng `--resume`) | dừng: mất máy ở PhoBERT epoch 56 (lần đọc cuối 03:47 UTC: F1 tốt nhất 0,6390 epoch 19, MAE 3,548 epoch 45; số giữa chừng, không có `metrics.json`) |
| 5 | Kéo về Mac, `torch.load` `best.pt` + `best_sal.pt` | không làm được (mất máy) |
| 6 | Tác giả chấm `test` (`scripts/t30_test.py --confirm-test`), kéo `metrics_test.json` | chưa |
| 7 | Checklist `vast/README.md` → báo tác giả destroy | chưa |

## Run (seed 42; số từ `metrics.json`, `external_37k/metrics.json`)

| Run | Dev F1 | Dev MAE | Epoch tốt nhất (F1 / MAE) | Ext37k F1 strict | Ext37k MAE | Thời gian |
|---|---|---|---|---|---|---|
| dl-mtl-phobert-rnn-sal17chunk-h256-s42 | | | | | | |
| dl-mtl-xlmr-rnn-sal17chunk-h256-s42 | | | | | | |
| dl-mtl-visobert-rnn-sal17chunk-h256-s42 | | | | | | |
| dl-mtl-bamibert-rnn-sal17chunk-h256-s42 | | | | | | |
