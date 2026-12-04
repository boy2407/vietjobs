# T32 — MTL RNN h256 / conv 64 cho 4 encoder còn lại (chẩn đoán)

Tác giả giao 2026-12-03, sau T30 ([sheet](T30-mtl-rnn-h256.md)).

## Mục tiêu

T30 cho thấy CafeBERT MTL RNN h256 / conv 64 hơn h100 / conv 50 trên dev (F1 0,6425 vs 0,6320;
MAE 3,480 vs 3,508), test (F1 0,6262 vs 0,6174; MAE 3,847 vs 3,932) và ext37k (MAE 5,994 vs 7,310).
T32 kiểm xem hiệu ứng đó có lặp lại ở PhoBERT, XLM-R, ViSoBERT, BamiBERT không.

**Chỉ chẩn đoán:** không thay mô hình chốt `dl-mtl-cafebert-rnn-sal17chunk-s42` (chọn trên dev trước
khi mở test). Không chọn lại mô hình dựa trên `test` hay ext37k. Số v3 không so trực tiếp với số trên
`splits/` (v2) (AGENTS.md Rule 5 mục 7).
Đổi 2026-12-04: mô hình chốt là CafeBERT h256 của T30, chọn trên dev; BamiBERT h256 ở đây hòa
trên dev và được ghi là phương án tương đương ([ADR 0001](../docs/adr/0001-mo-hinh-chot.md)).

## Cấu hình

Lược đồ v3 (`VIETJOBS_SPLITS=splits-sal17-11c`), cắt đoạn, `last4`, cùng loss, 80 epoch, patience 12,
seed 42 — giống hệt run h100 `dl-mtl-{enc}-rnn-sal17chunk-s42`, chỉ đổi `--hidden 100 → 256`,
`--conv-channels 50 → 64`. Script: `scripts/vast_run_t32.sh`; máy: Đợt 31
([vast/dot-31-t32-mtl-rnn-h256.md](../vast/dot-31-t32-mtl-rnn-h256.md)).

| Encoder | max-len | batch encode | Run ID |
|---|---|---|---|
| phobert | 256 | 64 | `dl-mtl-phobert-rnn-sal17chunk-h256-s42` |
| xlmr | 512 | 32 | `dl-mtl-xlmr-rnn-sal17chunk-h256-s42` |
| visobert | 512 | 32 | `dl-mtl-visobert-rnn-sal17chunk-h256-s42` |
| bamibert | 1024 | 16 | `dl-mtl-bamibert-rnn-sal17chunk-h256-s42` |

## Checklist

- [x] Script `scripts/vast_run_t32.sh`, sheet này, file Đợt 31 (`CHƯA THUÊ`)
- [ ] Thuê máy (tác giả), upload, `pytest -q`, ghi phiên bản thư viện
- [ ] 4 run có `metrics.json` + `best.pt` + `best_sal.pt`
- [ ] `config.json` mỗi run chỉ khác run h100 ở `hidden`, `conv_channels`, `run_id`
- [ ] Ext37k (`scripts/t30_ext37k.py`, cổng dev KHỚP) và dev bỏ 8 trường (`scripts/t30_dev_3cot.py`)
- [ ] Kéo về, `torch.load` hai checkpoint mỗi run, ghi `04-results.md` (dòng dev + `-ext37k`)
- [ ] Chấm `test` (tác giả gõ `scripts/t30_test.py --confirm-test`), dòng `-test` test-informed
- [ ] `scripts/export_runs.py`; bảng h100 vs h256 cho 5 encoder
- [ ] Checklist `vast/README.md` qua → báo tác giả destroy
- [ ] `docs/06` §5.10 (chỉ khi tác giả bảo)

## Nhật ký

| Date | Who | What |
|---|---|---|
| 2026-12-03 | Claude | Tạo task, script `scripts/vast_run_t32.sh` (giai đoạn rnn của `vast_run_t23.sh`, chỉ MTL, thêm chấm ext37k + dev bỏ 8 trường sau mỗi run, xoá cache token theo encoder). Chờ thuê máy |
| 2026-12-03 | Claude | Đợt 31 (RTX 5080) chạy từ 01:28 UTC; PhoBERT ~139 s/epoch. Tác giả: XLM-R train trên desktop Windows (cùng máy với run h100 của XLM-R; ext37k, dev bỏ 8 trường và `test` chấm trên desktop). 02:25 UTC dừng script vast ngay sau epoch 22 (đã ghi `last.pt`), chạy lại với `phobert visobert bamibert`; PhoBERT tiếp từ epoch 23 |
| 2026-12-03 | Claude | Máy Đợt 31 đóng ssh từ sau 03:47 UTC (PhoBERT epoch 56, chưa có `metrics.json`), không vào lại được → PhoBERT train lại. 11:18 (giờ desktop) XLM-R bắt đầu trên desktop (Scheduled Task `t32-xlmr`, encode rồi train). Tác giả thuê Đợt 32: m:156126, 2× RTX 5070 Ti, EPYC 7452, RAM 64 GB, đĩa 150 GB; GPU 0 PhoBERT → ViSoBERT, GPU 1 BamiBERT; mỗi run xong kéo về Mac ngay |
| 2026-12-03 | Claude | Đợt 32: `pip install -e . --no-deps` xong, `pytest -q` 225 passed / 17 skipped (kiểm lại trên máy). 05:00 UTC mở tmux `t32a` (GPU 0: PhoBERT → ViSoBERT) và `t32b` (GPU 1: BamiBERT). XLM-R trên desktop: epoch 1 xong sau 1.809 s (`history.jsonl`, RTX 5060), val F1 0,2054 |
| 2026-12-03 | Claude | XLM-R trên desktop chậm vì tràn VRAM: RTX 5060 8 GB, 7,67 GB riêng + 12,29 GB bộ nhớ dùng chung (PCIe 4.0 x8), 44 W, đĩa đọc 0 B/s; tắt app nền chỉ trả 0,11 GB. Tác giả: chuyển XLM-R sang Đợt 32. 05:12 UTC dừng Scheduled Task `t32-xlmr` và hai tiến trình python sau epoch 1 (thư mục run dở để nguyên trên desktop); tmux `t32c` chạy XLM-R trên GPU 1 sau BamiBERT. Script xoá cache theo tên encoder (ViSoBERT và XLM-R cùng len512) |
| 2026-12-03 | Claude | Đợt 32 tốc độ (`history.jsonl`, `seconds` cộng dồn): PhoBERT epoch 1 183,5 s, epoch 2 154,3 s (RTX 5080 Đợt 31: ~139 s); BamiBERT epoch 1 209,7 s, epoch 2 227,0 s; PhoBERT epoch 2–4 trung bình 161,9 s. Cảnh báo OOM tự hồi phục ở cả hai (CUDACachingAllocator, run không dừng); VRAM 12,5 / 11,4 GB |
| 2026-12-03 | Claude | PhoBERT h256 xong trên Đợt 32 (80 epoch, 12.470 s; F1 tốt nhất @31, MAE tốt nhất @75; chạy đủ 80 epoch vì MAE còn giảm). Dev: macroF1=0,6380, MAE=3,51tr. ext37k strict: macroF1=0,6049, MAE=5,14tr, rho=0,688. Kéo về Mac (`torch.load` hai checkpoint OK); `config.json` so với run h100 chỉ khác `hidden`, `conv_channels`, `run_id`. Bước dev bỏ 8 trường lỗi vì thiếu `data/processed/splits-sal17/dev.csv` trên máy thuê (đã biết); chưa có số |
| 2026-12-03 | Claude | BamiBERT h256 xong trên Đợt 32 (67 epoch, 13.699,8 s; F1 tốt nhất @15, MAE tốt nhất @55). Dev: macroF1=0,6420, MAE=3,51tr. ext37k strict: macroF1=0,6823, MAE=6,12tr, R2log=0,073, rho=0,525. Kéo về Mac, `torch.load` OK, `config.json` chỉ khác `hidden`, `conv_channels`, `run_id`. 09:08 UTC XLM-R bắt đầu train trên GPU 1 |
| 2026-12-03 | Claude | ViSoBERT h256 xong trên Đợt 32 (dừng sớm sau 35 epoch, 6.876,7 s; F1 tốt nhất @15, MAE tốt nhất @23). Dev: macroF1=0,6117, MAE=3,67tr. ext37k strict: macroF1=0,6057, MAE=5,37tr, R2log=0,289, rho=0,553. Kéo về Mac, `torch.load` OK, `config.json` chỉ khác `hidden`, `conv_channels`, `run_id`. GPU 0 rảnh từ 10:41 UTC; XLM-R epoch 28 @195,9 s/epoch |
| 2026-12-03 | Claude | Tác giả chấm test trên Đợt 32 GPU 0 (`scripts/t30_test.py`, n=6056, cổng dev KHOP cả ba): phobert macroF1=0.6219, MAE=3.80tr, R2log=0.646; bamibert macroF1=0.6266, MAE=3.85tr, R2log=0.638; visobert macroF1=0.5934, MAE=4.06tr, R2log=0.609. Đã kéo `metrics_test.json` về Mac, ghi dòng `-test` (test-informed, author 2026-12-02, after ext37k). Còn lại: XLM-R |
| 2026-12-03 | Claude | XLM-R h256 xong trên Đợt 32 (dừng sớm sau 53 epoch, 10295.1 s; F1 tốt nhất @21, MAE tốt nhất @41). Dev: macroF1=0,6381, MAE=3,60tr. ext37k strict: macroF1=0.6342, MAE=5.30tr, R2log=0.258, rho=0.646. Kéo về Mac, `torch.load` OK, `config.json` chỉ khác `hidden`, `conv_channels`, `run_id`. Chờ chấm test |
| 2026-12-03 | Claude | Tác giả chấm test XLM-R h256 trên Đợt 32 GPU 0 (n=6056): macroF1=0.6198, MAE=3.95tr, R2log=0.623. Đã kéo `metrics_test.json`, ghi dòng `-test` (test-informed). Cả bốn encoder của Đợt 32 đã có dev, ext37k, test |
| 2026-12-03 | Claude | Ghi 5 dòng h256 (PhoBERT, CafeBERT, XLM-R, ViSoBERT, BamiBERT) vào sheet Weekly Report: tab `Dashboard-v2` (dev, dòng 47–51) và `Score_v2` (test + ext37k, dòng 47–51, trước dòng Ghi chú chung); đọc lại đúng. `export_runs.py` chạy lại (870 lần chạy). Checklist `vast/README.md` mục 1–3 đạt, chờ tác giả destroy |
| 2026-12-04 | Tác giả + Claude | Phiên grilling chốt mô hình: mô hình chốt đổi từ h100 `dl-mtl-cafebert-rnn-sal17chunk-s42` sang h256 `dl-mtl-cafebert-rnn-sal17chunk-h256-s42` (cao nhất trên dev: F1 0,6425, MAE 3,480). Bản h256 được chạy sau khi test của h100 đã mở; số test của nó là test-informed. Xem [ADR 0001](../docs/adr/0001-mo-hinh-chot.md), task [T34](T34-chot-mo-hinh.md) |
