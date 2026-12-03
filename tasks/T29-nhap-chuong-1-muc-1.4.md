# Nháp mục 1.4 — gộp 1.4, 1.4.1, 1.4.2 thành một mục, bỏ Bảng 1.1 (T29)

Tác giả yêu cầu ngày 2026-12-03. Nội dung lấy từ các đoạn đã có trong Doc, sắp lại:
vì sao dùng BERT (có bài báo đã đánh giá), rồi hai bài về dự đoán nghề và lương.

---

### 1.4. Các công trình liên quan

Đề tài dùng các mô hình ngôn ngữ họ BERT làm bộ mã hóa vì hướng này đã được đánh giá trên văn bản tiếng Việt. Nguyễn Thanh Luân, Nguyễn Văn Kiệt và Nguyễn Lưu Thùy Ngân [19] xây dựng bộ đánh giá SMTCE gồm bốn bài phân loại bình luận mạng xã hội tiếng Việt và so sánh bảy mô hình họ BERT được tinh chỉnh. Trên cả bốn bộ, mô hình đứng đầu đều là mô hình đơn ngữ tiếng Việt; ví dụ PhoBERT đạt macro-F1 65,44 % trên VSMEC, so với 59,74 % của kết quả gốc. Trong nhóm đa ngữ, chỉ XLM-R theo kịp. Các tác giả cũng lưu ý mô hình đơn ngữ không thắng ở mọi bài toán. Vì vậy đề tài không chọn sẵn một mô hình, mà so sánh cả bộ mã hóa đơn ngữ lẫn đa ngữ trên cùng dữ liệu tin tuyển dụng.

Hai công trình gần với đề tài nhất là hai công trình dự đoán nghề và lương từ tin tuyển dụng tiếng Việt.

Bộ dữ liệu của đề tài được công bố bởi Phạm Dinh, Nguyễn Huy và El-Haj [13]: 48.092 tin tuyển dụng thu thập từ TopCV, thuộc 16 nhóm ngành, phủ 34 tỉnh thành. Bài báo đánh giá cả hai bài toán phân loại nhóm ngành và ước lượng lương, nhưng chỉ bằng các mô hình ngôn ngữ lớn sinh văn bản (Qwen2.5-7B, Llama-SEA-LION-v3-8B và một số mô hình khác) ở các chế độ zero-shot, few-shot và tinh chỉnh LoRA. Kết quả tốt nhất cho phân loại là macro-F1 0,42. Khi chỉ tinh chỉnh trên VietJobs, kết quả tốt nhất cho ước lượng lương là RMSE 10,60 triệu và R² 0,17. Đầu vào của bài lương chỉ gồm chức danh, loại hợp đồng, địa điểm, quốc gia và kinh nghiệm, không gồm mô tả công việc. Bài báo không có mốc so sánh từ bộ mã hóa như PhoBERT, và chia dữ liệu theo tỷ lệ 80/10/10, khác với đề tài, nên các con số không so sánh trực tiếp được.

Tran, Vo và Luu [14] dự đoán chức danh từ mô tả công việc tiếng Việt dưới dạng phân loại đa nhãn với 68 chức danh. Họ dùng đầu mạng Bi-GRU‖Bi-LSTM→CNN trên các bộ mã hóa mBERT, XLM-R, PhoBERT và DistilBERT. Kết quả tốt nhất thuộc về mBERT, với F1 62,20 % trên tập dev và 47,44 % trên tập test. Đầu RNN của đề tài kế thừa kiến trúc này.

Chưa công trình nào trong ba công trình trên huấn luyện chung một mô hình cho cả nhóm ngành lẫn mức lương, so sánh năm bộ mã hóa ở chế độ đóng băng, hay đọc văn bản mô tả để ước lượng lương trên bộ dữ liệu VietJobs. Đề tài nhắm vào khoảng trống đó.
