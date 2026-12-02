# T28 — Chấm test và ext37k cho 90 run v3 trên vast.ai

Gộp T23.6, T23.6b, T23.11, T23.11b (`tasks/T23-train-lai.md`) vào một lần thuê.
Quyết định chốt trong phiên grilling 2026-12-02 (tác giả "yes hết theo gợi ý").

## Quyết định đã chốt

1. **Phạm vi:** 90 run trên `splits-sal17-11c`, gồm 75 Dense (`dl-{cat,sal,mtl}-{enc}-dense-sal17{,chunk}-s42..46`)
   và 15 RNN (`dl-{cat,sal,mtl}-{enc}-rnn-sal17chunk-s42`). Mỗi run chấm `test` (6.056 tin), rồi ext37k.
2. **Mô hình chốt** chọn trên dev, trước khi mở test: **`dl-mtl-cafebert-rnn-sal17chunk-s42`**
   (macro-F1 0,6320, MAE 3,5078 triệu). Đây là mô hình tốt nhất khi xét cả macro-F1 lẫn MAE
   trong năm MTL RNN. Bảng số dev ở log của T23.
3. **Cổng dev:** chấm lại `dev` theo đúng đường lúc train (Rule 4), so với `metrics.json`. Lệch quá 1e-3
   thì không chấm `test` cho run đó.
4. **`--confirm-test` do tác giả gõ** (Rule 5). Session chạy cổng dev, chuẩn bị lệnh, rồi dừng chờ.
5. **Máy thuê:** GPU có ≥ 16 GB VRAM, đĩa ≥ 120 GB, trần 10 USD. Tác giả thuê.
6. **Sổ sách:** `04-results.md` (chỉ ghi thêm), `docs/06-baseline-dl.md`, `docs/10-danh-gia-ngoai.md`, T23, `vast/`,
   workbook (`scripts/export_runs.py`) và markdown `docs/bao-cao/`. Google Doc khóa luận
   không thuộc task này.
7. **Đợt 29:** máy đã destroy (tác giả xác nhận); sửa trạng thái trong `vast/README.md`.

## Checklist

- [x] Script chấm cho RNN đơn nhiệm (cat, sal) và cho Dense, có cổng dev như `scripts/score_t23_mtl_rnn.py`
- [x] `vast/dot-30-t28-cham-test.md` (CHƯA THUÊ) và dòng mới trong `vast/README.md`; sửa trạng thái đợt 29
- [x] Tác giả thuê máy; tải lên code, splits, artifacts cần cho 90 run
- [x] Cổng dev qua cho cả 90 run
- [x] Tác giả gõ lệnh `--confirm-test`; chấm test và ext37k
- [x] Kéo về Mac và qua checklist `vast/README.md` trước khi destroy
- [ ] Cập nhật sổ sách (mục 6); `pytest -q` xanh; commit theo từng phần ≤ 100 dòng

**Xong khi:** cả 90 run có `metrics_test.json` và `external_37k/metrics.json` trên Mac, mọi file ở mục 6
mang số mới, và máy đã destroy.

## Nhật ký

| Date | Who | What |
|---|---|---|
| 2026-12-02 | Claude | Tạo task sau grilling; chốt mô hình `dl-mtl-cafebert-rnn-sal17chunk-s42` trên dev |
| 2026-12-02 | Claude | `scripts/score_t28.py`; cổng dev thử trên Mac cho 30 Dense PhoBERT: KHỚP 30/30. `vast/dot-30` (CHƯA THUÊ); đợt 29 → đã destroy. Chờ tác giả thuê máy |
| 2026-12-02 | Claude | Đợt 30 (RTX 5080, m:124691): phạm vi thật 165 run (150 Dense + 15 RNN). Cổng dev KHỚP 165/165. Tác giả tự gõ lệnh chấm test (hook chặn Claude); 165 `metrics_test.json` + 165 ext37k về Mac. Mô hình chốt test F1 0,6174 / MAE 3,932. Còn: destroy, sổ sách mục 6 |

## Prompt cho session mới

```text
Làm task T28 trong repo vietjobs (branch t22-cot-moi-loc-xung-dot): chấm test và ext37k cho 90 run v3 trên một máy vast.ai mà tôi sẽ thuê.

Đọc trước: AGENTS.md (nhất là Rule 4, 5, 7, 13, 14), tasks/T28-cham-test-vast.md (quyết định đã chốt, checklist), tasks/T23-train-lai.md (các run, log ngày 2026-12-02 về mô hình chốt), vast/README.md và vast/kinh-nghiem.md, scripts/score_t23_mtl_rnn.py (mẫu chấm có cổng dev) và scripts/vast_score_mtl_rnn.sh.

Việc cần làm theo thứ tự:
1. Viết script chấm cho RNN đơn nhiệm (cat, sal) và cho Dense (cắt bỏ và cắt đoạn), theo mẫu score_t23_mtl_rnn.py: cùng đường vào như lúc train, cổng dev lệch > 1e-3 thì DỪNG run đó, không có --confirm-test thì chỉ chạy cổng dev, cache test/ext37k chỉ ghi vào --tmp.
2. Tạo vast/dot-30-t28-cham-test.md (CHƯA THUÊ), thêm dòng vào vast/README.md, sửa trạng thái đợt 29 (máy đã destroy). Ghi danh sách file cần tải lên, lệnh upload/run/download, và yêu cầu máy: GPU ≥ 16 GB VRAM, đĩa ≥ 120 GB, trần 10 USD.
3. Dừng, báo tôi thuê máy. Khi tôi đưa ssh: tải lên, chạy cổng dev cho cả 90 run, cập nhật file đợt từng bước.
4. Cổng qua hết thì DỪNG và đưa tôi lệnh có --confirm-test. Bạn không tự gõ lệnh đó.
5. Sau khi tôi chạy xong: kéo kết quả về Mac, qua checklist vast/README.md, báo tôi destroy.
6. Ghi sổ: docs/04-results.md (chỉ ghi thêm), docs/06-baseline-dl.md, docs/10-danh-gia-ngoai.md, tasks/T23-train-lai.md, tasks/T28, vast/, scripts/export_runs.py, markdown docs/bao-cao/. Không sửa Google Doc khóa luận.

Ràng buộc: mô hình chốt là dl-mtl-cafebert-rnn-sal17chunk-s42, đã chọn trên dev; điểm test không dùng để chọn lại. Không sửa nhãn, không đổi dữ liệu, không ghi vào test.csv. Không dùng git worktree. Commit từng phần ≤ 100 dòng, không ghi trailer AI; chỉ push khi tôi bảo. Hỏi tôi trước khi dừng bất kỳ tiến trình nào đang chạy.
```
