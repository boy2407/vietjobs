# Đợt 33 — T29: chấm mô hình chốt trên `train` (độ lệch và phương sai, mục 4.8.3)

**Task:** 047 ([tasks/047-cham-train-bias-variance.md](../tasks/047-cham-train-bias-variance.md)).
**Script:** `scripts/score_train_mtl.py` (chấm lại `dev` làm cổng, rồi chấm `train`; không đọc `test`).
**Run:** `dl-mtl-cafebert-rnn-sal17chunk-h256-s42` (`best.pt` epoch 19, `best_sal.pt` epoch 78) và 5 run
`dl-mtl-cafebert-dense-sal17chunk-s42`…`s46` (thân Dense, train trên `cpu`, chấm trên `cpu`).
**Trạng thái:** XONG, kết quả đã ở Mac, chờ tác giả destroy (2026-12-11).

**Vì sao cần GPU:** script phải nhúng lại `train` (21.801 tin) và `dev` (2.422 tin) bằng CafeBERT, giữ vectơ
của 4 tầng cuối, cắt đoạn 512 token. Trên Mac không còn cache này, và Mac chỉ có CPU Intel.

**Máy cần (theo các đợt đã đo):**

| Hạng mục | Mức cần | Căn cứ |
|---|---|---|
| GPU | 1 card, VRAM ≥ 12 GB; ưu tiên RTX 5080 / 4090 / 3080 Ti | 3080 Ti 12 GB nhúng CafeBERT 512 dùng 4,9 GB (`kinh-nghiem.md`, Đợt 26) |
| Đĩa | ≥ 100 GB, NVMe; kiểm `df -h / /workspace` trước | cache token CafeBERT last4: ~40 GB train + ~4 GB dev (`kinh-nghiem.md`, Đợt 17–20) |
| RAM | ≥ 64 GB | như Đợt 30 |
| CPU | mạnh từng lõi, không chia sẻ | bước chuẩn hoá chạy một lõi (`kinh-nghiem.md`) |
| Thư viện | torch 2.14.1+cu132, transformers 4.46.3, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1 | `env` trong `metrics.json` của run; Đợt 30 cùng bộ này chấm lại dev khớp 165/165 |
| Vị trí | tránh máy Trung Quốc (pip treo) và đường lên chậm | `kinh-nghiem.md`, Đợt 27 và 32 |
| Giá, trần | ~0,30 USD/giờ; trần **3 USD** | Đợt 30: RTX 5080 0,300 USD/giờ |

**Thời gian ước tính (chưa đo):** nhúng 24.223 tin ở 30,8–45 tin/s (Đợt 3, Đợt 26) mất khoảng 9–13 phút, chưa
tính số đoạn thêm do cắt đoạn; cộng tải lên, cài venv, tải CafeBERT: khoảng 1 giờ.

**Máy thuê:** m:155123 (Japan), 1× RTX 5080 16 GB (driver 595.99.02), AMD Ryzen 7 9700X (16 luồng), RAM 60 GB,
ổ 100 GB, $0,268/giờ. `ssh -p 50135 root@114.17.50.67`. Thư viện: Python 3.12.16, torch 2.14.1+cu132,
transformers 4.46.3, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, pyarrow 26.0.1, underthesea 9.5.0 — trùng `env` của run.

## File tải lên

- `src/`, `scripts/`, `requirements-dl.txt`
- `data/processed/manifest.json`, `data/processed/splits-sal17-11c/` (`test.csv` không cần; không đọc)
- `artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/` (`best.pt`, `best_sal.pt`, `scaler.npz`, `config.json`, `metrics.json`)

## Lệnh (thay PORT, IP)

```bash
# tải lên
tar czf - src scripts requirements-dl.txt data/processed/manifest.json \
  data/processed/splits-sal17-11c/train.csv data/processed/splits-sal17-11c/dev.csv \
  data/processed/splits-sal17-11c/manifest.json \
  artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42 \
  | ssh -p PORT root@IP 'mkdir -p /workspace/vietjobs && cd /workspace/vietjobs && tar xzf -'

# trên máy: venv như Đợt 29/30 (torch của image + pyarrow, protobuf, sentencepiece, scipy, underthesea)
cd /workspace/vietjobs && export VIETJOBS_SPLITS=splits-sal17-11c PYTHONPATH=src
mkdir -p logs && python scripts/score_train_mtl.py --device cuda | tee logs/t29-train.txt

# kéo về
scp -P PORT root@IP:/workspace/vietjobs/artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/metrics_train.json \
  artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/
scp -P PORT root@IP:/workspace/vietjobs/logs/t29-train.txt logs/
```

## Bước

| Bước | Việc | Trạng thái |
|---|---|---|
| 1 | Tác giả thuê máy; kiểm `nvidia-smi`, `df -h / /workspace`, `free -g` | xong |
| 2 | venv, ghi phiên bản thư viện vào đây | xong (torch của image, cài thêm phần còn lại) |
| 3 | Tải lên | xong, 248 MB trong 17 s |
| 4 | `score_train_mtl.py` trong tmux `t29`: cổng dev khớp `metrics.json` (lệch ≤ 1e-4), rồi chấm train | xong, EXIT=0; 6/6 run qua cổng dev; nhúng 47,6–59,3 tin/s; đĩa dùng 23 GB |
| 5 | Kéo `metrics_train.json` và log về Mac | xong: 6 tệp `metrics_train.json`, `logs/t29-train.txt` |
| 6 | Kiểm theo `vast/README.md`, tác giả destroy | chưa |

## Kết quả

Nguồn: `artifacts/<run_id>/metrics_train.json`. Cổng dev: điểm tính lại trùng `metrics.json` ở cả 6 run.
train 21.801 tin (cả 21.801 tin có lương), dev 2.422 tin.

| Run | Thiết bị | macro-F1 train | macro-F1 dev | MAE train | MAE dev |
|---|---|---|---|---|---|
| `dl-mtl-cafebert-rnn-sal17chunk-h256-s42` | cuda | 0.6976 | 0.6425 | 1.051 | 3.480 |
| `dl-mtl-cafebert-dense-sal17chunk-s42` | cpu | 0.6677 | 0.6233 | 3.210 | 4.088 |
| `dl-mtl-cafebert-dense-sal17chunk-s43` | cpu | 0.6756 | 0.6312 | 2.138 | 4.053 |
| `dl-mtl-cafebert-dense-sal17chunk-s44` | cpu | 0.6520 | 0.6256 | 2.229 | 4.054 |
| `dl-mtl-cafebert-dense-sal17chunk-s45` | cpu | 0.6538 | 0.6256 | 2.561 | 4.057 |
| `dl-mtl-cafebert-dense-sal17chunk-s46` | cpu | 0.6406 | 0.6235 | 3.247 | 4.063 |
