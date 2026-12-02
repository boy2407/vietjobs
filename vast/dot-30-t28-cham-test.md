# Đợt 30 — T28: chấm `test` và ext37k cho 90 run v3

**Task:** T28 ([tasks/T28-cham-test-vast.md](../tasks/T28-cham-test-vast.md)), gộp T23.6, T23.6b, T23.11, T23.11b.
**Script:** `scripts/score_t28.py` (75 Dense + 10 RNN đơn nhiệm), `scripts/score_t23_mtl_rnn.py` (5 MTL RNN).
**Trạng thái:** T28 và T30 xong, kết quả đã ở Mac; chưa destroy (chờ tác giả).

**Mô hình chốt (chọn trên dev, trước khi mở test):** `dl-mtl-cafebert-rnn-sal17chunk-s42`.
Điểm test không dùng để chọn lại.

**Máy cần:** GPU ≥ 16 GB VRAM, đĩa ≥ 120 GB (cache token chunked của ext37k và test nằm ở `--tmp`,
xoá theo từng encoder), RAM ≥ 64 GB, trần **10 USD**. Tác giả thuê.

**Cổng dev đã thử trên Mac (2026-12-02):** 30 run PhoBERT Dense (cắt bỏ + cắt đoạn), nhúng lại dev
trên `cpu` → KHỚP 30/30 (lệch MAE lớn nhất ~3e-6). Không đọc `test`.

**Máy thuê:** m:124691 (Australia), 1× RTX 5080 16 GB (driver 595.91.07, capability 12.0), Ryzen 9 79xx
24 luồng, RAM 61 GB, ổ 120 GB, $0,300/giờ. `ssh -p 50412 root@203.121.204.241`. Thư viện: torch 2.14.1+cu132,
numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, transformers 4.46.3, scipy 1.18.1, underthesea 9.5.0.
Tải từ HuggingFace đo 49 MB/s.

**Phạm vi thật: 165 run, không phải 90.** Mẫu tên trong T28 gồm 150 Dense (cắt bỏ 75 + cắt đoạn 75) và 15 RNN.
Con số 90 của T23 có trước khi thêm Dense cắt đoạn (T23.5c). Cổng dev chạy cho cả 165.

## File tải lên

- `src/`, `scripts/`, `requirements-dl.txt`
- `data/processed/manifest.json`, `data/processed/splits-sal17-11c/` (train, dev, test, manifest — 246 MB; `test.csv` chỉ đọc)
- `data/external/vietjobs37k/ext37k-sal.csv`, `crosswalk_60_to_16.json`
- `artifacts/dl-{cat,sal,mtl}-*-{dense-sal17,dense-sal17chunk,rnn-sal17chunk}-s4?` — đúng 165 thư mục (không kèm `t24*`)

## Lệnh (thay PORT, IP)

```bash
# tải lên (zsh không tách $(ls ...) chứa nhiều dòng trong một biến: dùng mảng R=($(ls -d ...)); "${R[@]}")
tar czf - src scripts requirements-dl.txt data/processed/manifest.json data/processed/splits-sal17-11c \
  data/external/vietjobs37k/ext37k-sal.csv data/external/vietjobs37k/crosswalk_60_to_16.json \
  $(ls -d artifacts/dl-*-dense-sal17-s4? artifacts/dl-*-dense-sal17chunk-s4? artifacts/dl-*-rnn-sal17chunk-s42) \
  | ssh -p PORT root@IP 'mkdir -p /workspace/vietjobs && cd /workspace/vietjobs && tar xzf -'

# trên máy: venv như Đợt 29 (torch của image + pyarrow, protobuf, sentencepiece, scipy, underthesea)
cd /workspace/vietjobs && export VIETJOBS_SPLITS=splits-sal17-11c PYTHONPATH=src
# cổng dev (Claude chạy)
python scripts/score_t28.py --kind dense --tmp /workspace/tmp28 | tee -a logs/t28-gate.txt
python scripts/score_t28.py --kind rnn   --tmp /workspace/tmp28 | tee -a logs/t28-gate.txt
python scripts/score_t23_mtl_rnn.py      --tmp /workspace/tmp28 | tee -a logs/t28-gate.txt
# chấm test + ext37k: TÁC GIẢ gõ, cùng ba lệnh trên thêm --confirm-test

# kéo về
ssh -p PORT root@IP "cd /workspace/vietjobs && tar czf - artifacts/dl-*sal17*/metrics_test.json artifacts/dl-*sal17*/external_37k logs" | tar xzf - -C .
```

## Bước

| Bước | Việc | Trạng thái |
|---|---|---|
| 1 | Thuê máy; kiểm `nvidia-smi`, `df -h /workspace`, `free -g` | xong |
| 2 | venv + ghi phiên bản thư viện vào đây | xong |
| 3 | Tải lên (165 thư mục run, 165 `best.pt`) | xong |
| 4 | Cổng dev 165 run, `logs/t28-gate.txt`: KHỚP 165/165 (Dense 150, RNN 10, MTL RNN 5) | xong |
| 5 | Tác giả chạy `--confirm-test` (một lệnh, tmux `test`, 07:09 UTC), `logs/t28-test.txt` | xong |
| 6 | Kéo về Mac: 165 `metrics_test.json` + 165 `external_37k/metrics.json` | xong |
| 7 | Checklist `vast/README.md`: đợt này không train, `best.pt`/`metrics.json` gốc đã ở Mac từ trước → báo destroy | xong |

## Run (MTL RNN, seed 42; số từ `metrics_test.json`, `external_37k/metrics.json`)

| Run | Test macro-F1 | Test MAE | Ext37k F1 strict | Ext37k MAE |
|---|---|---|---|---|
| **dl-mtl-cafebert-rnn-sal17chunk-s42 (chốt)** | 0.6174 | 3.932 | 0.6206 | 7.310 |
| dl-mtl-phobert-rnn-sal17chunk-s42 | 0.6254 | 3.969 | 0.6134 | 5.941 |
| dl-mtl-xlmr-rnn-sal17chunk-s42 | 0.6216 | 4.034 | 0.6279 | 5.350 |
| dl-mtl-bamibert-rnn-sal17chunk-s42 | 0.6215 | 4.029 | 0.6242 | 5.150 |
| dl-mtl-visobert-rnn-sal17chunk-s42 | 0.5929 | 4.176 | 0.6102 | 5.512 |

Số test là test-informed; không dùng để chọn lại mô hình.

## T30 trên cùng máy

| Bước | Việc | Trạng thái |
|---|---|---|
| 8 | `t30.sh` trong tmux `t30`: encode token cắt đoạn CafeBERT train+dev, train `dl-mtl-cafebert-rnn-sal17chunk-h256-s42` | xong 12:28 UTC, 80/80 epoch, 3 giờ 32 phút |
| 9 | Chấm ext37k run h256 (`scripts/t30_ext37k.py`, cổng dev KHỚP); phép thử dev bỏ 8 trường | xong; `metrics.json`, `best.pt`, `best_sal.pt`, `external_37k/` ở Mac, `torch.load` được |

| Run | Dev F1 | Dev MAE | Ext37k F1 strict | Ext37k MAE | R² log | ρ |
|---|---|---|---|---|---|---|
| `dl-mtl-cafebert-rnn-sal17chunk-h256-s42` | 0,6425 | 3,480 | 0,6291 | 5,994 | 0,093 | 0,646 |
