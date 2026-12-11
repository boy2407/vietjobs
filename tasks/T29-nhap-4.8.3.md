# T29 — nháp mục 4.8.3 Độ lệch và phương sai (bản 3, theo khung 7 khía cạnh của tác giả)

Nháp cho Chương 4 của Doc báo cáo. Tác giả duyệt xong mới ghi vào Doc. Bản trước nằm trong lịch sử git
(`cf7dc62`), bản đang ở Doc là bản 1 đã sửa văn (`5176de3`).

---

#### 4.8.3. Độ lệch và phương sai

Mục này tách phần sai của mô hình chốt thành độ lệch và phương sai theo định nghĩa ở mục 2.4.2. Muốn vậy cần điểm trên chính tập train. Đề tài chấm lại mô hình chốt trên 21.801 tin train, tại đúng hai checkpoint đã chọn theo dev: epoch 19 cho đầu ngành và epoch 78 cho đầu lương. Để thấy ảnh hưởng của độ phức tạp kiến trúc, đề tài chấm thêm 5 lần chạy của mô hình đa nhiệm thân Dense trên cùng bộ mã hóa CafeBERT. Trước khi chấm train, điểm dev của cả 6 mô hình được tính lại và khớp với kết quả đã ghi. Bảng 4.14 tóm tắt các số dùng trong mục này.

Bảng 4.14: Độ lệch và phương sai của mô hình chốt và mô hình đa nhiệm thân Dense (CafeBERT)

| Chỉ số | Mô hình chốt (thân RNN) | Thân Dense (5 lần chạy) |
|---|---|---|
| Số tham số | 4.928.401 | 332.433 |
| macro-F1 trên train | 0,6976 | 0,6579 ± 0,0138 |
| macro-F1 trên dev | 0,6425 | 0,6258 ± 0,0032 |
| Độ lệch: mốc tham chiếu 0,8133 trừ macro-F1 train | 0,1157 | 0,1554 ± 0,0138 |
| Phương sai: macro-F1 train trừ dev | 0,0550 | 0,0321 ± 0,0120 |
| MAE trên train (triệu đồng) | 1,051 | 2,677 ± 0,528 |
| MAE trên dev (triệu đồng) | 3,480 | 4,063 ± 0,015 |
| Phương sai: MAE dev trừ train (triệu đồng) | 2,429 | 1,386 ± 0,516 |

Mô hình chốt học được đặc trưng có giá trị dự báo. Trên dev, nó hơn xa hai cách đoán không dùng mô hình, và hơn dò tuyến tính trên cùng vectơ CafeBERT 0,0482 macro-F1 và 0,72 triệu MAE (Bảng 4.11). Phần thân mạng vì vậy rút ra được thông tin mà một lớp tuyến tính trên cùng vectơ không rút ra được.

Ở bài toán ngành, mô hình chốt còn thiếu khớp. Mốc tham chiếu là macro-F1 0,8133 ở mục 4.6: với mỗi nội dung ba cột chính trên train, luôn đoán nhãn chiếm đa số của nội dung đó. Mô hình chốt chỉ đạt 0,6976 trên train, thiếu 0,1157 so với mốc. Nghĩa là ngay trên những tin đã học, mô hình vẫn chưa học hết phần có thể học. Mốc này tính trên ba cột chính, còn mô hình đọc 11 cột, nên nó chỉ là mốc gần đúng. Mốc cũng không bằng 1, vì cùng một nội dung có thể mang nhiều nhãn; phần sai đó thuộc về nhãn chứ không thuộc về độ lệch của mô hình.

Ở bài toán lương, độ lệch không phải vấn đề chính. MAE trên train chỉ 1,051 triệu, tức mô hình khớp sát lương của các tin đã học. Bài toán lương không có mốc tham chiếu tương tự mốc 0,8133, nên độ lệch của lương không tính ra được thành một khoảng cách.

Phương sai khác nhau ở hai bài toán. Với ngành, macro-F1 giảm 0,0550 từ train sang dev, chỉ bằng khoảng một nửa độ lệch 0,1157. Với lương, MAE tăng từ 1,051 triệu trên train lên 3,480 triệu trên dev, gấp 3,3 lần. Như vậy độ lệch lớn hơn phương sai ở bài toán ngành, còn phương sai là phần chính ở bài toán lương.

Kiến trúc phức tạp hơn đổi độ lệch lấy phương sai. Thân RNN có 4.928.401 tham số, gấp gần 15 lần thân Dense (mục 4.2.3). So với thân Dense, thân RNN giảm độ lệch của ngành từ 0,1554 xuống 0,1157, nhưng tăng khoảng train–dev từ 0,0321 lên 0,0550. Với lương, MAE trên train giảm từ 2,677 xuống 1,051 triệu, còn khoảng dev–train tăng từ 1,386 lên 2,429 triệu. Phần độ lệch giảm được lớn hơn phần phương sai tăng thêm, nên thân RNN vẫn tốt hơn trên dev ở cả hai bài toán. Mô hình chốt đã dùng dropout và weight decay (Bảng 4.1) cùng làm mịn nhãn (mục 4.2); với các biện pháp này, khoảng dev–train của lương vẫn còn 2,429 triệu.

Quá khớp theo epoch chỉ thấy ở đầu ngành. Macro-F1 trên dev của mô hình chốt cao nhất ở epoch 19 (0,6425), rồi giảm còn 0,6161 ở epoch 80, trong khi mất mát phân loại trên train vẫn giảm từ 1,277 xuống 0,891. Quá khớp của đầu ngành bắt đầu sau epoch 19, và checkpoint chọn theo dev giữ lại 0,6425. Trên 80 lần chạy có đầu phân loại, mức giảm từ epoch tốt nhất tới epoch cuối có trung vị 0,0093 với thân Dense (65 lần chạy) và 0,0157 với thân RNN (15 lần chạy). Đầu lương thì khác: MAE trên dev vẫn giảm tới epoch 78. Khoảng dev–train lớn của lương vì vậy không đến từ việc học quá lâu; đề tài chưa đo nguyên nhân của nó.

Kết quả ổn định khi chạy lại trên cùng tập train. Mỗi cấu hình thân Dense được chạy 5 lần. Trên 13 cấu hình phân loại và đa nhiệm, độ lệch chuẩn của macro-F1 trên dev nằm trong khoảng 0,0023 đến 0,0068, đều nhỏ hơn ngưỡng hòa 0,008 ở mục 4.1. Khoảng train–dev của ngành ở thân Dense là 0,0321 ± 0,0120. MAE trên train của thân Dense dao động từ 2,138 đến 3,247 triệu, vì epoch tốt nhất của đầu lương khác nhau giữa các lần chạy, từ 14 đến 48. Độ ổn định này chỉ cho biết kết quả có lặp lại được không. Nó không đo phương sai khi đổi sang một tập train khác, và mô hình chốt chỉ chạy một lần.

Mô hình giữ được kết quả trên dữ liệu chưa dùng để chọn mô hình. Từ dev sang test, macro-F1 giảm 0,016 và MAE tăng 0,37 triệu (mục 4.7.2). Khoảng này nhỏ, nên việc chọn mô hình trên dev không làm điểm dev bị đẩy lên nhiều. Nhưng nó không thay cho khoảng train–dev: phương sai của bài toán lương vẫn lớn. Trên VietJobs-37K, MAE tăng lên 5,994 triệu, do bộ này thiếu tám trường phụ (mục 4.9).

Các yếu tố giới hạn được tách theo mức bằng chứng. Đã đo: 93,9 % lỗi phân loại trên dev nằm ở các cặp ngành có tin xung đột nhãn trong train (mục 4.8.1); 280 tin dev gần trùng một tin train chỉ đạt macro-F1 0,4747, so với 0,6551 trên phần còn lại (mục 4.8.1); cỡ lớp không quyết định ngành nào bị đoán kém (Bảng 4.13). Chưa xác nhận: nguyên nhân của khoảng 0,1157 tới mốc tham chiếu, và nguyên nhân của khoảng dev–train ở bài toán lương. Bộ mã hóa được giữ cố định khi huấn luyện, nên vectơ đầu vào có thể là một giới hạn, nhưng đề tài chưa có phép đo nào kiểm tra điều này.

Tóm lại, mô hình chốt gặp hai vấn đề khác nhau. Ở bài toán ngành, vấn đề chính là độ lệch: thiếu 0,1157 macro-F1 so với mốc tham chiếu ngay trên train, gấp đôi khoảng train–dev 0,0550; và phần lớn lỗi nằm ở các cặp ngành mà chính nhãn không nhất quán. Ở bài toán lương, vấn đề chính là phương sai: MAE trên dev gấp 3,3 lần trên train. Các hướng cải thiện tương ứng nêu ở mục 5.3: hướng 1 và 2 cho nhãn của bài toán ngành, hướng 3 và 4 cho bài toán lương.

---

> **Nguồn số liệu:** điểm train và dev của 6 mô hình: `artifacts/<run_id>/metrics_train.json` từ
> `scripts/score_train_mtl.py` (Đợt 33, 2026-12-11; cổng dev khớp `metrics.json` ở cả 6 run); tổng hợp độ lệch,
> phương sai, trung bình ± độ lệch chuẩn: `artifacts/eda/bias-variance-v3.json` từ `scripts/t29_bias_variance.py`.
> Mốc tham chiếu 0,8133: `artifacts/eda/t24-ceiling.json` (`segmented.oracle_macro_f1`). Số tham số: mục 4.2.3.
> Epoch tốt nhất của đầu lương ở thân Dense: `best_epoch_sal` trong `metrics.json` của `dl-mtl-cafebert-dense-sal17chunk-s4{2..6}`.
> Đường học của mô hình chốt: `artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/history.jsonl`, epoch 19 / 78 / 80.
> Độ lệch chuẩn giữa các lần chạy và mức giảm theo epoch: `artifacts/eda/variance-v3.json` (`scripts/t29_variance_v3.py`).
> Mốc cơ sở, dev–test, VietJobs-37K, tin xung đột, tin gần trùng: các mục và bảng được dẫn trong bài.
