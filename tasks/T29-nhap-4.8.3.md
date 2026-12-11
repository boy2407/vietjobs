# T29 — nháp mục 4.8.3 Độ lệch và phương sai (bản 4, ngắn, dựa vào hình)

Nháp cho Chương 4 của Doc báo cáo. Tác giả duyệt xong mới ghi vào Doc. Bản 3 (dài, có Bảng 4.14) nằm ở
commit `0d982b3`; bản đang ở Doc là bản 1 đã sửa văn (`5176de3`).

Hình: `docs/figures/bv/bv-04a-do-lech-phuong-sai-nganh.png` (Hình 4.3), `bv-04b-phuong-sai-luong.png`
(Hình 4.4), `bv-01b-macro-f1-dev.png` (Hình 4.5, đã có từ trước).

---

#### 4.8.3. Độ lệch và phương sai

Để tách độ lệch và phương sai (mục 2.4.2), đề tài chấm lại mô hình chốt trên 21.801 tin train, tại đúng hai checkpoint đã chọn theo dev. Để so độ phức tạp kiến trúc, đề tài chấm thêm 5 lần chạy của mô hình đa nhiệm thân Dense trên cùng CafeBERT. Điểm dev tính lại của cả 6 mô hình khớp với kết quả đã ghi.

[Hình 4.3]
Hình 4.3: Độ lệch và phương sai của bài toán ngành (macro-F1; thân Dense là trung bình ± độ lệch chuẩn của 5 lần chạy)

Ở bài toán ngành, độ lệch lớn hơn phương sai (Hình 4.3). Mốc tham chiếu 0,8133 là macro-F1 khi luôn đoán nhãn đa số của mỗi nội dung ba cột chính trên train (mục 4.6). Ngay trên train, mô hình chốt còn thiếu 0,1157 so với mốc, gấp đôi khoảng train–dev 0,0550. So với thân Dense, thân RNN giảm độ lệch nhưng tăng phương sai, và vẫn cao hơn trên dev.

[Hình 4.4]
Hình 4.4: Phương sai của bài toán lương (MAE, triệu đồng; thân Dense là trung bình ± độ lệch chuẩn của 5 lần chạy)

Ở bài toán lương, phương sai là phần chính (Hình 4.4). MAE trên dev của mô hình chốt gấp 3,3 lần trên train. Bài toán lương không có mốc tham chiếu như bài toán ngành, nên độ lệch của lương không tính được thành một khoảng cách.

[Hình 4.5]
Hình 4.5: Macro-F1 trên dev của mô hình chốt theo epoch

Đầu ngành bắt đầu quá khớp sau epoch 19 (Hình 4.5). Checkpoint chọn theo dev giữ lại macro-F1 0,6425 thay vì 0,6161 ở epoch 80. Đầu lương vẫn cải thiện trên dev tới epoch 78, nên khoảng dev–train của lương không đến từ việc học quá lâu.

Khi chạy lại 5 lần, độ lệch chuẩn macro-F1 trên dev của các cấu hình thân Dense chỉ từ 0,0023 đến 0,0068, dưới ngưỡng hòa 0,008. Từ dev sang test, macro-F1 giảm 0,016 (mục 4.7.2). Hai số này cho thấy kết quả lặp lại được và không bị đẩy lên do chọn mô hình trên dev; chúng không đo phương sai khi đổi tập train.

Tóm lại, bài toán ngành bị giới hạn chủ yếu bởi độ lệch, và 93,9 % lỗi phân loại nằm ở các cặp ngành có tin xung đột nhãn trong train (mục 4.8.1). Bài toán lương bị giới hạn chủ yếu bởi phương sai. Các hướng cải thiện nêu ở mục 5.3.

---

> **Nguồn số liệu:** train và dev của 6 mô hình: `artifacts/<run_id>/metrics_train.json` (`scripts/score_train_mtl.py`,
> Đợt 33, 2026-12-11; cổng dev khớp `metrics.json` ở cả 6 run); độ lệch, phương sai, trung bình ± độ lệch chuẩn:
> `artifacts/eda/bias-variance-v3.json` (`scripts/t29_bias_variance.py`); hình 4.3, 4.4: `scripts/t29_bias_variance_figs.py`.
> Mốc 0,8133: `artifacts/eda/t24-ceiling.json`. Đường học, epoch 19 / 78 / 80:
> `artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/history.jsonl`; hình 4.5: `scripts/t29_variance_figs.py`.
> Độ lệch chuẩn giữa các lần chạy: `artifacts/eda/variance-v3.json`. Dev–test và 93,9 %: mục 4.7.2, 4.8.1.
