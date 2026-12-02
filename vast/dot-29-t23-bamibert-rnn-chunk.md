# Đợt 29 — T23: BamiBERT RNN cắt đoạn (cat, sal, MTL) trên `splits-sal17-11c`

**Task:** T23.7–T23.10, phần BamiBERT ([tasks/T23-train-lai.md](../tasks/T23-train-lai.md)).
**Script:** `scripts/vast_run_t23.sh rnn:bamibert`.
**Trạng thái:** XONG, đã destroy (tác giả xác nhận 2026-12-02).

**Vì sao thuê.** Desktop Windows (RTX 5060 8 GB, RAM 31 GB) chạy RNN CafeBERT 395–490 s/epoch,
đo 2026-11-25: VRAM tràn 7,4 GB sang RAM, RAM trống còn 3–5 GB nên cache token (17,3 GB) bị đọc
lại từ đĩa mỗi epoch. Desktop offline từ đêm 2026-11-25. Tác giả chọn chạy BamiBERT trên vast.

**Dữ liệu.** `data/processed/splits-sal17-11c` (`VIETJOBS_SPLITS`), họ `masked`, 11 cột nối:
train 21.801 / dev 2.422 (lược đồ v3, AGENTS.md Rule 5 mục 7). Không đẩy `test.csv`.

**Cấu hình (giữ nguyên như desktop):** `--last4 --chunked`, max_len 1024, lr 3e-4, wd 0,01,
dropout 0,3, 80 epoch, patience 12, `--hidden 100 --conv-channels 50`, seed 42, `cuda`.
cat: CE + cw effective 0,999 + ls 0,05; sal: SmoothL1 β 0,1 + `--class-weight`; MTL α 5.
run_id: `dl-{cat,sal,mtl}-bamibert-rnn-sal17chunk-s42`.

**Khác máy.** 4 run RNN đã xong (PhoBERT ×3, cat CafeBERT) chạy trên desktop. Run ở đây khác GPU
và phiên bản thư viện; mỗi dòng log ghi device + `env.json` (Rule 13). Mức lệch giữa hai máy chưa đo.

**Máy cần:** GPU 24 GB, RAM ≥ 64 GB, NVMe, ổ ≥ 100 GB, CPU mạnh từng lõi (kinh-nghiem.md).
Cache token BamiBERT (768 chiều) chưa đo.

**Máy thuê:** m:113463, 1× RTX 5060 Ti 16 GB (driver 595.104.02, capability 12.0), AMD EPYC 7742 (128 luồng thấy được),
giới hạn RAM container 183,5 GB, ổ `/workspace` 120 GB, $0,228/giờ. `ssh -p 42181 root@158.181.52.19`
(proxy: `ssh -p 38703 root@ssh5.vast.ai`). Thư viện: torch 2.14.1+cu132, numpy 2.2.6, pandas 3.1.1,
scikit-learn 1.9.1, transformers 4.46.3.

## Bước

| Bước | Lệnh / việc | Trạng thái |
|---|---|---|
| 1 | Kiểm máy: `nvidia-smi`, `nproc`, `free -g`, `df -h /workspace`, torch + `cuda.get_device_capability()` | xong |
| 2 | venv: torch của image + numpy, pandas, scikit-learn, transformers 4.46.3, pyarrow, sentencepiece, protobuf, scipy; ghi phiên bản vào đây | xong |
| 3 | Đẩy `src/`, `scripts/`, `data/processed/manifest.json`, `splits-sal17-11c/{train,dev,manifest}`, `docs/04-results.md` | xong |
| 4 | `tmux new -s t23` → `bash scripts/vast_run_t23.sh rnn:bamibert` | đang chạy |
| 4b | `tmux new -s t23b` → chờ `t23` xong → `bash scripts/vast_run_t23.sh rnn:xlmr rnn:visobert` (tác giả, 2026-11-26: chạy song song với desktop) | xếp hàng 09:28 UTC |
| 5 | Kéo `artifacts/dl-*-bamibert-rnn-sal17chunk-s42` + `logs/` về Mac (tar qua ssh), kiểm `best.pt` | chưa |
| 6 | Checklist `vast/README.md` → destroy | chưa |

## Run

| Run | Kết quả dev | Epoch tốt nhất | Thời gian |
|---|---|---|---|
| dl-cat-bamibert-rnn-sal17chunk-s42 | macroF1 0.6402 | 24/36 | 02:48–04:33 |
| dl-sal-bamibert-rnn-sal17chunk-s42 | MAE 3.55tr, RMSE 7.24, R2log 0.653 | 51/63 | 04:33–07:35 |
| dl-mtl-bamibert-rnn-sal17chunk-s42 | | | |
