# Dàn ý chỉnh sửa Chương 4. CÀI ĐẶT THỬ NGHIỆM VÀ KẾT QUẢ

Nguồn: Google Doc (xuất 2026-12-21, sửa lần cuối 2026-12-21T03:08:07Z; connector không trả revisionId), bản gốc: ../doc/doc.txt. Đề xuất theo ../huong-dan-chinh-sua.md.

Cách đọc: [giữ] không đổi · [sửa] đổi nội dung · [thêm] ý mới · [bỏ] xóa · [chuyển] dời đi chỗ khác. Mục ghi "(giữ nguyên)" không có ý nào đổi.
Sửa như dàn ý của /dan-y: xóa, thêm, kéo dòng; ghi "> Hướng: ..." dưới đề mục.

> Hướng chung: chỉ đổi những ý liên quan tới bất nhất nhãn, trần accuracy, độ lệch và phương sai.

## 4.1.–4.5. (giữ nguyên)
## 4.6. Thử nghiệm xử lý nhãn nhiễu
- [4.6-1] [giữ] Thiết lập: CafeBERT, Dense, cắt đoạn, 5 lần chạy trên CPU; ngưỡng giữ +0,01 macro-F1.
- [4.6-2] [giữ] [Bảng 4.9] Gốc 0,6296 ± 0,0023 so với nhãn mềm 0,6300 ± 0,0029.
- [4.6-3] [giữ] Nhãn mềm chỉ tăng 0,0004, không qua ngưỡng; giải thích bằng quy tắc chấm điểm chuẩn [21], [22], [23].
- [4.6-4] [thêm] Động cơ: mục 3.3.6 cho thấy khoảng 43 % tin trong nhóm cùng nội dung trái nhãn đa số; nhãn mềm là cách duy nhất đã thử để học tỷ lệ ngành của nhóm.
- [4.6-5] [chuyển sang 2.4.4] Định nghĩa IR của Liu và Setiono; lập luận "không mô hình nào như vậy đạt accuracy cao hơn" [25].
- [4.6-6] [chuyển sang 3.3.6] Phép đo trên ba cột chính, accuracy 0,8079.
- [4.6-7] [chuyển sang 4.8.1] Macro-F1 0,8133 / 0,7879 theo cách phá hòa; chỉ là điểm tham chiếu.
## 4.7. Kết quả của mô hình chốt (giữ nguyên)
## 4.8. Phân tích lỗi
- [4.8-1] [sửa] Câu mở: "phần sai còn lại nằm trên train hay do tổng quát hóa" thay "thuộc độ lệch hay phương sai".
### 4.8.1. Sai số trên train và khả năng tổng quát hóa (đổi tên từ "Độ lệch và phương sai")
- [4.8.1-1] [sửa] Hai khoảng cách theo [26] là chỉ báo: trần → train cho độ lệch, train → dev cho tổng quát hóa. Chấm lại mô hình chốt trên 21.801 tin train.
- [4.8.1-2] [sửa] Ngành: accuracy train 0,6805, dev 0,6775, khoảng 0,0029; khoảng tới trần 0,1302 (ba trường, 0,8107) và 0,2957 (11 trường, 0,9762); khoảng train–dev macro-F1 0,0550. Phần sai nằm chủ yếu trên train.
- [4.8.1-3] [sửa] Khoảng tới trần không phải độ lệch lý thuyết; macro-F1 0,8133 của bộ đoán đa số chỉ là điểm tham chiếu, không phải trần macro-F1 (thay đoạn "Mốc này là trần do nhãn...").
- [4.8.1-4] [sửa] [Hình 4.3] Chú thích: "macro-F1 của bộ đoán nhãn đa số theo ba trường (train), chỉ để tham chiếu".
- [4.8.1-5] [sửa] Lương: MAE dev 3,480 gấp 3,3 lần train 1,051: dấu hiệu quá khớp (thay "giới hạn chủ yếu bởi phương sai").
- [4.8.1-6] [giữ] [Hình 4.4–4.6] Đầu ngành quá khớp sau epoch 19; đầu lương tốt tới epoch 78; giữ checkpoint riêng.
- [4.8.1-7] [giữ] [Hình 4.7] RNN quá khớp theo epoch rõ hơn Dense; độ lệch chuẩn Dense 0,0023–0,0068.
- [4.8.1-8] [thêm] Mô hình chốt chỉ chạy một lần, các khoảng cách chưa có khoảng tin cậy theo seed.
- [4.8.1-9] [sửa] Tóm lại: phần sai bài toán ngành nằm chủ yếu trên train; bài toán lương có dấu hiệu quá khớp.
- [4.8.1-10] [sửa] Nguồn số liệu: thêm experiments/label_inconsistency/results/ir_results.csv.
### 4.8.2. Lỗi phân loại
- [4.8.2-1] [giữ] 507 nhóm / 1.034 tin xung đột trên chuỗi 11 cột (khớp phép đo mới); có thể trỏ thêm sang 3.3.6.
### 4.8.3. Lỗi ước lượng lương theo khoảng lương (giữ nguyên)
## 4.9. Đánh giá trên tập dữ liệu ngoài (giữ nguyên)
## 4.10. Thảo luận
- [4.10-1] [giữ] RNN hơn Dense ở cả năm bộ mã hóa.
- [4.10-2] [sửa] Phần sai ngành nằm chủ yếu trên train; lương có dấu hiệu quá khớp.
- [4.10-3] [thêm] Nhãn bất nhất giải thích một phần lỗi (ít nhất 18,93 % tin trái nhãn với tin cùng nội dung), nhưng mô hình còn cách trần ba trường 0,1302 trên train, nên không giải thích hết.
- [4.10-4] [thêm] Tám trường phụ làm hầu hết tin thành duy nhất mà không làm nhóm còn lại nhất quán hơn; chưa có thực nghiệm bỏ từng nhóm trường, nên không kết luận nhân quả.
- [4.10-5] [giữ] Hai đầu ra học với tốc độ khác nhau.
- [4.10-6] [giữ] Độ dao động Dense nhỏ hơn ngưỡng hòa; RNN và mô hình chốt chạy một lần.
- [4.10-7] [giữ] 710 tin test (11,7 %) gần trùng một tin train.
