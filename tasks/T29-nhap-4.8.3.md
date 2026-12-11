# T29 — nháp mục 4.8.3 Độ lệch và phương sai

Nháp cho Chương 4 của Doc báo cáo. Tác giả duyệt xong mới ghi vào Doc.

---

#### 4.8.3. Độ lệch và phương sai

Mục 2.4.2 tách phần sai của mô hình thành độ lệch và phương sai. Mỗi phần ứng với một câu hỏi. Độ lệch: mô hình có học được quy luật thật của dữ liệu không. Phương sai: mô hình có phụ thuộc quá mức vào chính tập train mà nó được học không. Mục này trả lời hai câu hỏi đó bằng các số đã đo.

Về độ lệch, mô hình chốt học được quy luật thật của dữ liệu. Trên dev, nó hơn rõ hai cách đoán không dùng mô hình, và hơn dò tuyến tính trên cùng vectơ CafeBERT 0,0482 macro-F1 (mục 4.7.3). Phần chưa học được vẫn còn: macro-F1 0,6425 còn cách trần do nhãn 0,8133 (mục 4.6). Phần lớn lỗi, 93,9 %, nằm ở các cặp ngành có tin xung đột nhãn trong train (mục 4.8.1). Ở các cặp này, cùng một nội dung tin đã mang hai nhãn khác nhau, nên mô hình không có một quy luật nhất quán để học.

Về phương sai, ba phép đo cho thấy mô hình không phụ thuộc quá mức vào tập train.

Thứ nhất, kết quả gần như không đổi khi chạy lại. Mỗi cấu hình đầu Dense cắt đoạn được chạy 5 lần. Trên 13 cấu hình phân loại và đa nhiệm, độ lệch chuẩn của macro-F1 nằm trong khoảng 0,0023 đến 0,0068, đều nhỏ hơn ngưỡng hòa 0,008 ở mục 4.1. Trên 5 cấu hình ước lượng lương, độ lệch chuẩn của MAE nằm trong khoảng 0,024 đến 0,035 triệu đồng.

Thứ hai, kết quả giữ được trên dữ liệu mô hình chưa thấy. Test không được dùng để chọn mô hình. Từ dev sang test, macro-F1 chỉ giảm 0,016 và MAE tăng 0,37 triệu (mục 4.7.2).

Thứ ba, phần học thuộc được chặn lại. Trong một lần chạy, macro-F1 trên dev tăng tới một epoch tốt nhất rồi giảm. Trên 80 lần chạy có đầu phân loại, mức giảm từ epoch tốt nhất tới epoch cuối có trung vị 0,0093 với đầu Dense (65 lần chạy) và 0,0157 với đầu RNN (15 lần chạy). Đầu RNN có nhiều tham số hơn (mục 4.2.3) và cũng giảm nhiều hơn. Ở mô hình chốt, macro-F1 trên dev cao nhất ở epoch 19 (0,6425) rồi giảm còn 0,6161 ở epoch 80, trong khi mất mát phân loại trên train vẫn giảm từ 1,277 xuống 0,891. Đó là dấu hiệu mô hình bắt đầu học thuộc train. Checkpoint chọn theo dev giữ lại macro-F1 0,6425 thay vì 0,6161.

Như vậy mô hình chốt không gặp vấn đề phương sai lớn. Phần sai còn lại dồn vào các cặp ngành mà chính nhãn trong train không nhất quán.

---

> **Nguồn số liệu:** `artifacts/eda/variance-v3.json` từ `scripts/t29_variance_v3.py` (chạy lại
> 2026-12-10, bỏ họ `-t24base` vì trùng lần chạy `dl-cat-cafebert-dense-sal17chunk`):
> khóa `seed_spread` (13 họ `f1_macro`, 5 họ `mae_trieu`), khóa `best_vs_last` (80 lần chạy;
> trung vị tính riêng cho tên có `dense` và `rnn`). Mô hình chốt:
> `artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/history.jsonl`, epoch 19 / 78 / 80
> (`val_macro_f1`, `train_loss_cat`, `val_mae_trieu`).

> Số dẫn lại từ mục khác của Chương 4: mốc không mô hình `artifacts/eda/floors-sal17-11c.json`; dò tuyến tính
> `probe-cafebert-{cat,sal}-sal17chunk` trong `docs/04-results.md`; trần do nhãn `artifacts/eda/t24-ceiling.json`;
> lỗi theo cặp ngành `artifacts/eda/loi-xung-dot-dev.json`; dev và test của mô hình chốt `metrics.json`,
> `metrics_test.json`.
