# 047 — Chấm mô hình chốt trên train cho mục 4.8.3 (độ lệch và phương sai)

**Mục tiêu:** có macro-F1 và MAE trên `train` của `dl-mtl-cafebert-rnn-sal17chunk-h256-s42` tại hai checkpoint
đã chọn, để mục 4.8.3 tính được khoảng cách tham chiếu–train (độ lệch) và train–dev (phương sai) theo khung
7 khía cạnh tác giả đưa ra ngày 2026-12-11.

## Việc

- [x] Kiểm kê số đã có cho 7 khía cạnh; thiếu đúng điểm train (log chỉ có mất mát train)
- [x] `scripts/score_train_mtl.py`: đường dữ liệu như `train_mtl.py`, cổng dev so `metrics.json`
- [x] Tệp đợt thuê `vast/dot-33-t29-cham-train.md` (CHƯA THUÊ)
- [x] Tác giả thuê máy (Đợt 33); chạy script; kéo `metrics_train.json` về
- [ ] Viết lại mục 4.8.3 theo khung 7 khía cạnh, kèm bảng tham chiếu / train / dev / test
- [ ] `/kiem-tra-van`, `/kiem-tra-chinh-xac`, tác giả duyệt, ghi Doc và repo

## Xong khi

`metrics_train.json` có trên Mac, cổng dev khớp, và mục 4.8.3 trên Doc dùng số train có nguồn.

## Nhật ký

- 2026-12-11 — Viết script và tệp Đợt 33. Script mới chỉ kiểm cú pháp: `.venv-dl` trên Mac không nạp được torch
  (thiếu `libtorch_cpu.dylib`), và Mac không có cache vectơ train. Script dừng nếu dev tính lại lệch quá 1e-4.
- 2026-12-11 — Đợt 33 (RTX 5080, Japan): script mở rộng sang 5 run Dense CafeBERT đa nhiệm. 6/6 run qua cổng dev.
  Mô hình chốt: train macro-F1 0.6976, MAE 1.051 (dev 0.6425 / 3.480). Dense 5 lần chạy: train macro-F1
  0.6579 ± 0.0138, khoảng train–dev 0.0321 ± 0.0120; MAE train 2.677 ± 0.528, khoảng dev–train 1.386 ± 0.517.
  MAE train của Dense dao động mạnh vì epoch tốt nhất của đầu lương khác nhau (14–48). Máy chưa destroy.
