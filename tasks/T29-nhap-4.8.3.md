# T29 — nháp mục 4.8.3 Độ lệch và phương sai

Nháp cho Chương 4 của Doc báo cáo. Tác giả duyệt xong mới ghi vào Doc.

---

#### 4.8.3. Độ lệch và phương sai

Mục 2.4.2 chia phần sai của mô hình thành độ lệch và phương sai. Mục này đo hai dấu hiệu
của phương sai trên dev: kết quả dao động bao nhiêu khi chạy lại cùng một cấu hình, và kết quả giảm bao
nhiêu từ epoch tốt nhất tới epoch cuối.

Mỗi cấu hình đầu Dense cắt đoạn được chạy 5 lần. Trên 13 cấu hình phân loại và đa
nhiệm, độ lệch chuẩn của macro-F1 giữa 5 lần chạy nằm trong khoảng 0,0023 đến 0,0068. Trên 5
cấu hình ước lượng lương, độ lệch chuẩn của MAE nằm trong khoảng 0,024 đến 0,035 triệu đồng.
Mọi độ lệch chuẩn của macro-F1 đều nhỏ hơn ngưỡng hòa 0,008 ở mục 4.1. Một chênh lệch dưới ngưỡng này có thể chỉ do chạy lại.

Trong một lần chạy, macro-F1 trên dev tăng tới một epoch tốt nhất rồi giảm. Nếu lúc đó mất mát trên train vẫn giảm thì mô hình đang bắt đầu học thuộc train. Trên 80 lần chạy có đầu phân
loại, đề tài đo mức giảm macro-F1 từ epoch tốt nhất tới epoch cuối. Mức giảm có trung vị
0,0093 với đầu Dense (65 lần chạy) và 0,0157 với đầu RNN (15 lần chạy). Đầu RNN có nhiều tham số hơn (mục 4.2.3) và cũng giảm nhiều hơn.

Mô hình chốt cho thấy rõ dấu hiệu này. Macro-F1 trên dev cao nhất ở epoch 19 (0,6425), rồi
giảm còn 0,6161 ở epoch 80. Cùng khoảng đó, mất mát phân loại trên train giảm từ 1,277 xuống
0,891. Đầu lương thì vẫn cải thiện tới epoch 78, với MAE trên dev 3,480 triệu. Vì hai đầu ra
tốt nhất ở hai thời điểm khác nhau, đề tài giữ checkpoint riêng cho từng đầu (mục 4.2.3).
Checkpoint chọn theo dev giữ lại macro-F1 0,6425 thay vì 0,6161 của epoch cuối.

Như vậy độ dao động giữa các lần chạy của đầu Dense nhỏ hơn ngưỡng hòa, và phần học thuộc được chặn bằng
checkpoint chọn theo dev. Phần sai còn lại dồn vào các cặp ngành có tin xung đột nhãn
(mục 4.8.1).

---

> **Nguồn số liệu:** `artifacts/eda/variance-v3.json` từ `scripts/t29_variance_v3.py` (chạy lại
> 2026-12-10, bỏ họ `-t24base` vì trùng lần chạy `dl-cat-cafebert-dense-sal17chunk`):
> khóa `seed_spread` (13 họ `f1_macro`, 5 họ `mae_trieu`), khóa `best_vs_last` (80 lần chạy;
> trung vị tính riêng cho tên có `dense` và `rnn`). Mô hình chốt:
> `artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/history.jsonl`, epoch 19 / 78 / 80
> (`val_macro_f1`, `train_loss_cat`, `val_mae_trieu`).
