# Đợt 30 — T28: chấm `test` và ext37k cho 90 run v3

**Task:** T28 ([tasks/T28-cham-test-vast.md](../tasks/T28-cham-test-vast.md)), gộp T23.6, T23.6b, T23.11, T23.11b.
**Script:** `scripts/score_t28.py` (75 Dense + 10 RNN đơn nhiệm), `scripts/score_t23_mtl_rnn.py` (5 MTL RNN).
**Trạng thái:** ĐANG CHẠY cổng dev (từ 2026-12-02).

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
# tải lên
tar czf - src scripts requirements-dl.txt data/processed/manifest.json data/processed/splits-sal17-11c \
  data/external/vietjobs37k/ext37k-sal.csv data/external/vietjobs37k/crosswalk_60_to_16.json \
  $(ls -d artifacts/dl-*-dense-sal17-s4? artifacts/dl-*-dense-sal17chunk-s4? artifacts/dl-*-rnn-sal17chunk-s42)  # zsh: dùng mảng R=($(...)); "${R[@]}" \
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
| 4 | Cổng dev 165 run (KHỚP/LỆCH), `logs/t28-gate.txt`, tmux `gate` | đang chạy |
| 5 | Tác giả chạy `--confirm-test` | chưa |
| 6 | Kéo về Mac, đủ 90 `metrics_test.json` + `external_37k/metrics.json` | chưa |
| 7 | Checklist `vast/README.md` → báo destroy | chưa |
