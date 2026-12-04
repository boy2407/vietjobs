# Bàn giao T32 — dán toàn bộ file này vào phiên mới

Bạn tiếp tục task **T32** của repo VietJobs (`/Users/trnghia/Project/vietjobs`, nhánh `t22-cot-moi-loc-xung-dot`).
Trả lời tôi bằng tiếng Việt. Đọc trước: `AGENTS.md` (= `CLAUDE.md`), `tasks/T32-mtl-rnn-h256-4enc.md`,
`vast/dot-32-t32-mtl-rnn-h256-2gpu.md`, `vast/dot-31-t32-mtl-rnn-h256.md`, `vast/kinh-nghiem.md`, `scripts/vast_run_t32.sh`,
`scripts/t30_ext37k.py`, `scripts/t30_dev_3cot.py`, `scripts/t30_test.py`.

## Mục tiêu T32

Train MTL RNN cắt đoạn trên lược đồ v3 (`VIETJOBS_SPLITS=splits-sal17-11c`) với `--hidden 256 --conv-channels 64`, mọi thứ
khác giữ nguyên như run h100 `dl-mtl-{enc}-rnn-sal17chunk-s42`. Run ID `dl-mtl-{enc}-rnn-sal17chunk-h256-s42`.
Chỉ chẩn đoán: không thay mô hình chốt `dl-mtl-cafebert-rnn-sal17chunk-s42`, không chọn lại mô hình theo `test` hay ext37k.
Số v3 không so với số trên `splits/` (v2). CafeBERT h256 đã có từ T30.

| Encoder | max-len | batch encode | Chạy ở đâu |
|---|---|---|---|
| phobert | 256 | 64 | vast Đợt 32, GPU 0 (train lại từ đầu) |
| visobert | 512 | 32 | vast Đợt 32, GPU 0, sau PhoBERT |
| bamibert | 1024 | 16 | vast Đợt 32, GPU 1 |
| xlmr | 512 | 32 | desktop Windows (đang chạy) |

## Trạng thái lúc bàn giao (2026-12-03 ~05:00 UTC)

**Đợt 31 — mất máy.** ssh đóng từ sau 03:47 UTC, không kéo được gì. PhoBERT lúc đó epoch 56 (F1 0,6390 @19, MAE 3,548 @45,
số giữa chừng). Đã ghi sổ.

**Đợt 32 — máy mới, CHƯA TRAIN.** m:156126, instance 63805745, host 623333 (China), 2× RTX 5070 Ti 16 GB, EPYC 7452,
RAM giới hạn container 120 GB, đĩa 150 GB. `ssh -p 58319 root@142.252.100.103` (lần đầu cần `-o StrictHostKeyChecking=accept-new`;
khoá đã được thêm vào known_hosts). Cùng IP với máy Đợt 31 đã chết — nếu ssh đóng kết nối ngay, đó là lỗi phía host.
- Đã tải lên `/workspace/vietjobs` (262 MB): `src scripts tests resources requirements*.txt pyproject.toml docs/04-results.md
  data/processed/manifest.json data/processed/splits-sal17-11c data/external/vietjobs37k/{ext37k-sal.csv,crosswalk_60_to_16.json}
  artifacts/dl-mtl-{phobert,visobert,bamibert}-rnn-sal17chunk-s42/config.json`.
- Thư viện đã cài xong qua mirror Aliyun (PyPI gốc bị chặn/rất chậm ở Trung Quốc — luôn dùng
  `pip install -i https://mirrors.aliyun.com/pypi/simple ...`): numpy 2.5.5, pandas 3.1.2, pyarrow 26.0.1, scikit-learn 1.9.1,
  scipy 1.18.1, transformers 4.46.3, sentencepiece 0.2.3, protobuf 7.36.2, underthesea 9.5.0, pyvi 0.1.1, pytest 9.2.0; torch của image 2.14.1+cu132.
- CHƯA xác nhận: `pip install -e . --no-deps` và `pytest -q` (lệnh cuối bị tác giả ngắt giữa chừng — kiểm lại, đừng giả định).
  Chưa ghi phiên bản thư viện vào file Đợt 32. Chưa mở tmux.
- Model HuggingFace sẽ tải lúc encode; nếu chậm/bị chặn, hỏi tác giả trước khi đổi sang mirror (`HF_ENDPOINT=https://hf-mirror.com`).

**Desktop Windows — XLM-R đang chạy.** `ssh desktop` (Tailscale 100.101.220.47, user `admin`, đã cấu hình trong `~/.ssh/config`).
Repo ở `C:\Users\trnghia\vietjobs` (code ở `5513350`, có thay đổi chưa commit trong `docs/04-results.md` và file chưa track
`scripts/score_t23_mtl_rnn.py` — không `git pull`, không đụng vào). Scheduled Task `t32-xlmr` (quyền Highest) chạy
`logs\t32-xlmr.ps1`: encode xlmr rồi train, bắt đầu 11:18 giờ desktop. Log: `logs\t32-desktop.txt`,
`logs\t32-encode-tok-xlmr.txt`, `logs\dl-mtl-xlmr-rnn-sal17chunk-h256-s42.txt`; history ở
`artifacts\dl-mtl-xlmr-rnn-sal17chunk-h256-s42\history.jsonl`. Desktop không có `scripts/t30_*.py`: chép riêng file sang khi chấm.

**Thiếu dữ liệu:** `data/processed/splits-sal17/dev.csv` không có trên Mac → bước dev bỏ 8 trường (`t30_dev_3cot.py`) sẽ lỗi;
chạy lại khi tác giả đưa file.

**Git:** 7 commit local chưa push (T32 script, sheet, file Đợt 31/32). Có thay đổi chưa commit: `vast/dot-32-t32-mtl-rnn-h256-2gpu.md`
và `tasks/T32-mtl-rnn-h256-4enc.md` (sửa mã máy thành m:156126) — commit chúng. Nhánh cũ lưu ở `backup/t22-local-before-t30-pull`;
`git stash` giữ bản `data/eda_xlsx/ket_qua_chay.xlsx` cũ (sinh lại được, không cần).

## Việc tiếp theo

1. Trên máy Đợt 32: `pip install -e . --no-deps`, `pytest -q`, ghi phiên bản thư viện vào file Đợt 32, commit.
2. Mở hai tmux (lệnh đã ghi trong file Đợt 32):
   - `t32a`: `CUDA_VISIBLE_DEVICES=0 TMP=/workspace/tmp32a LOG=logs/t32-gpu0.txt bash scripts/vast_run_t32.sh phobert visobert`
   - `t32b`: `CUDA_VISIBLE_DEVICES=1 TMP=/workspace/tmp32b LOG=logs/t32-gpu1.txt bash scripts/vast_run_t32.sh bamibert`
3. Sau 2–3 epoch, đo giây/epoch từ `history.jsonl` (trường `seconds` cộng dồn). Tham chiếu: PhoBERT 140 s/epoch trên RTX 5080
   cùng CPU. Chậm hơn ~200 s/epoch → báo tác giả để cân nhắc đổi máy (GPU máy này báo băng thông VRAM thấp bất thường).
   Theo dõi OOM ở BamiBERT 1024 (PhoBERT đã dùng 12,5 GB VRAM và có cảnh báo OOM tự hồi phục).
4. **Mỗi run xong là kéo về Mac ngay** (bài học Đợt 31): `metrics.json`, `best.pt`, `best_sal.pt`, `config.json`, `history.jsonl`,
   `scaler.npz`, `predictions_dev.parquet`, `external_37k/`, log; kiểm `torch.load` được hai checkpoint. Diff `config.json` với run h100:
   chỉ được khác `hidden` 100→256, `conv_channels` 50→64, `run_id`.
5. Ghi `docs/04-results.md` (chỉ nối thêm): dòng dev do `train_mtl` ghi trên máy thuê, và dòng `-ext37k` theo đúng định dạng dòng
   `dl-mtl-cafebert-rnn-sal17chunk-h256-s42-ext37k`.
6. Chấm `test`: KHÔNG tự chạy (hook của repo chặn). Đưa tác giả lệnh cho từng run:
   `VIETJOBS_ALLOW_TEST=1 ssh -p <port> root@<ip> 'cd /workspace/vietjobs && PYTHONPATH=src VIETJOBS_SPLITS=splits-sal17-11c /venv/main/bin/python scripts/t30_test.py --tmp /workspace/tmp32a <cờ xác nhận test> <run_id> 2>&1 | grep -a "DEV\|TEST\|Error"'`
   (cờ xác nhận test xem trong `scripts/t30_test.py`). Sau đó kéo `metrics_test.json`, ghi dòng `-test` theo định dạng dòng
   `dl-mtl-cafebert-rnn-sal17chunk-h256-s42-test`, đánh dấu `test-informed(author 2026-12-02, after ext37k)`.
   XLM-R chấm trên desktop (cùng môi trường với lúc train).
7. Ghi sổ: `tasks/T32`, file Đợt 32, `vast/README.md`; chạy `.venv/bin/python scripts/export_runs.py`. Lập bảng h100 vs h256 cho
   5 encoder (kể cả CafeBERT từ T30): dev F1/MAE, test F1/MAE, ext37k F1/MAE/R² log/ρ, dev bỏ 8 trường MAE; mọi số từ
   `metrics.json` / `metrics_test.json` / `external_37k/metrics.json`. Ghi kèm biên độ do seed đã đo (MTL Dense cắt đoạn, 5 seed:
   F1 0,008–0,017, MAE 0,035–0,10) — chênh nhỏ hơn mức đó là chưa phân biệt được với nhiễu.
8. Báo tác giả khi checklist `vast/README.md` qua để tác giả destroy. Không tự destroy.

## Ràng buộc

- Không sửa nhãn, không đổi dữ liệu, không ghi vào `test.csv` hay bất cứ file nào trong `data/processed/`.
- Không dùng git worktree. Commit từng phần ≤ 100 dòng, không trailer AI, không nhắc AI; chỉ push khi tác giả bảo.
- **Hỏi tác giả trước khi dừng bất kỳ tiến trình nào đang chạy** (kể cả trên desktop).
- Không sửa `docs/bao-cao/` và Google Doc khóa luận. `docs/06` §5.10 chỉ sửa khi tác giả bảo.
- Tác giả theo dõi sát: báo cáo ngắn sau mỗi bước, đừng chạy lệnh dài im lặng; lệnh có thể quá 2 phút thì chạy nền hoặc trong tmux.
