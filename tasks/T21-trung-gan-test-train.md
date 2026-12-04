# T21 — Trùng gần giữa test và train mà `group_key` bỏ sót

**Mục tiêu:** đo, ghi lại và (nếu tác giả quyết) xử lý các tin test gần như sao chép một
tin train. Phát hiện trong buổi hỏi vặn báo cáo ngày 2026-11-22.

## Tóm tắt cho tác giả (đọc phần này là đủ)

- Mô hình **học theo từng tin riêng lẻ**. `group_key` không dùng lúc huấn luyện; nó chỉ
  quyết định mỗi tin rơi vào tập nào (train, dev hay test) khi chia dữ liệu.
- `group_key` chỉ gom các tin giống hệt nhau sau khi bỏ dấu, dấu câu và chữ hoa
  ([vitext.py:540](../src/vietjobs/vitext.py)). Khác một từ là khác nhóm.
- Đo được: 11,4 % tin test (1.089 / 9.541) có bản giống ≥ 90 % trong train.
  - Nhãn ngành trùng chỉ 30,6 %, nên macro-F1 test **không** bị thổi phồng. Đây còn là
    bằng chứng nhãn nhiễu: cùng nội dung, người đăng chọn ngành khác.
  - Lương trùng 82,8 % (773 cặp có lương), nên MAE test **có thể** thấp hơn thực tế.
- Mô hình chốt `dl-mtl-caf-rnn-b01-cw-s42-v2` dùng bộ chia mặc định `data/processed/splits`
  (dev n = 3.812 trong `metrics.json`), tức là chịu ảnh hưởng này.
- Repo đã có các bộ dữ liệu lọc trùng/lọc nhãn mâu thuẫn từ trước
  (`splits-dedup-norm-1label-mh`, `splits-minhash-1label`, T14). Chưa rõ kết quả của chúng
  đã được ghi vào `04-results.md` chưa.

## Checklist

- [x] Script chỉ đọc `scripts/near_dup_test_train.py` → `artifacts/eda/near_dup_test.json`
- [x] Ghi vào bao-cao §3.2 (lỗ hổng `group_key` + số đo)
- [x] Ghi bằng chứng nhãn nhiễu vào bao-cao §3.2 (đoạn "Cùng nội dung, khác nhãn ngành") và docs/01-data-audit.md §2
- [x] Ghi hạn chế vào §6.2 (Bảng 6.2 dòng 7 và 8)
- [x] Tác giả quyết (b): báo thêm điểm test trên phần sạch — đã ghi bảng vào bao-cao §3.2
- [x] Đo trên dev từ dự đoán có sẵn (`scripts/score_test_clean.py dev` → `metrics_dev_clean.json`):
      MAE toàn bộ 3,700 (khớp Dashboard_last4), phần sạch 3,774, phần gần trùng 3,141;
      macro-F1 toàn bộ 0,6322, phần sạch 0,6506, phần gần trùng 0,4596
- [x] Chấm test phần sạch trên vast dot-24: MAE toàn bộ 3,923 (khớp), sạch 4,109, gần trùng 2,552; macro-F1 toàn bộ 0,6278, sạch 0,6488, gần trùng 0,4511
- [x] Đo thêm phần test không gần trùng với **train + dev** (`clean_train_dev` trong
      `metrics_test_clean.json`; 1.312 tin bị loại, `vs_train_dev` trong `near_dup_test.json`):
      macro-F1 0,6511 (8.229 tin), MAE 4,116 (5.796 tin có lương)
- [x] Không bỏ tin khỏi `test` (Rule 5, đã giữ). Bỏ tin khỏi `train` là một thí nghiệm mới, cần train lại

## Đo lại trên v3 (`splits-sal17-11c`, 2026-12-04)

Cùng cách đo (Jaccard trên tập từ của tiêu đề + mô tả + yêu cầu, chữ thường), chạy bằng
`VIETJOBS_SPLITS=splits-sal17-11c .venv/bin/python scripts/near_dup_test_train.py test|dev`.
Nguồn: `artifacts/eda/near_dup_{test,dev}-splits-sal17-11c.json`.

| Ngưỡng Jaccard | Tin test (6.056) | Tỷ lệ | Cùng nhãn ngành | Lương bằng nhau | Tin dev (2.422) | Tỷ lệ dev |
|---|---|---|---|---|---|---|
| = 1,0 | 141 | 2,33 % | 23,4 % | 92,2 % | 62 | 2,56 % |
| ≥ 0,95 | 535 | 8,83 % | 29,4 % | 86,2 % | 216 | 8,92 % |
| ≥ 0,9 | 710 | 11,72 % | 30,9 % | 82,5 % | 280 | 11,56 % |
| ≥ 0,8 | 951 | 15,70 % | 35,2 % | 78,7 % | 389 | 16,06 % |

So với train + dev gộp, test có 842 tin ở ngưỡng ≥ 0,9.

Điểm mô hình chốt `dl-mtl-cafebert-rnn-sal17chunk-h256-s42` trên dev, tách theo ngưỡng 0,9,
từ `predictions_dev.parquet` (không chạy lại mô hình). Nguồn:
`artifacts/eda/near_dup_dev_score-splits-sal17-11c.json`.

| Phần dev | Số tin | macro-F1 | Accuracy | MAE (triệu) |
|---|---|---|---|---|
| Toàn bộ (khớp `metrics.json`) | 2.422 | 0,6425 | 0,6775 | 3,4804 |
| Sạch (Jaccard < 0,9) | 2.142 | 0,6551 | 0,7017 | 3,7028 |
| Gần trùng (≥ 0,9) | 280 | 0,4747 | 0,4929 | 1,7790 |

Đọc: giống v2. Nhãn ngành của cặp gần trùng phần lớn khác nhau (cùng nội dung, khác nhãn),
nên phần gần trùng kéo macro-F1 xuống chứ không thổi phồng. Lương của cặp gần trùng phần
lớn bằng nhau, nên MAE trên cả dev (3,480) thấp hơn MAE phần sạch (3,703). Test chưa tách
phần sạch: chưa có dự đoán từng tin của mô hình chốt trên test trong máy này.

## Tiêu chí xong

Báo cáo nói rõ lỗ hổng, có số đo và nguồn, và tác giả trả lời được câu hỏi của hội đồng
"test có trùng train không".

## Nhật ký

| Ngày | Ai | Việc |
|---|---|---|
| 2026-11-22 | Claude | Đo trùng gần, viết script và json, sửa §3.2 và Bảng 3.8 (số tin có lương theo manifest) |
| 2026-11-22 | Claude | Đo trùng gần trên dev và chấm phần sạch từ `predictions_dev.parquet` |
| 2026-11-22 | Claude | Chấm test phần sạch trên vast dot-24, cổng đạt |
| 2026-11-22 | Claude | Thêm phép so với train + dev vào hai script, chạy lại từ dự đoán đã lưu (không chạy mô hình) |
| 2026-11-22 | Claude | Thêm bảng điểm phần sạch (train; train + dev) vào bao-cao §3.2 |
| 2026-11-22 | Claude | Nhãn nhiễu vào §3.2 và 01-data-audit, hạn chế 7–8 vào §6.2; sửa bảng câu hỏi gửi thầy theo số test |
| 2026-12-04 | Claude | Đo lại trên v3 (test, dev), tách điểm dev của mô hình chốt; script ghi file có đuôi bộ chia |
