# Dàn ý chỉnh sửa Chương 1. TỔNG QUAN

Nguồn: Google Doc (xuất 2026-12-21, sửa lần cuối 2026-12-21T03:08:07Z; connector không trả revisionId), bản gốc: ../doc/doc.txt. Đề xuất theo ../huong-dan-chinh-sua.md.

Cách đọc: [giữ] không đổi · [sửa] đổi nội dung · [thêm] ý mới · [bỏ] xóa · [chuyển] dời đi chỗ khác. Mục ghi "(giữ nguyên)" không có ý nào đổi.
Sửa như dàn ý của /dan-y: xóa, thêm, kéo dòng; ghi "> Hướng: ..." dưới đề mục.

> Hướng chung: chỉ đổi những ý liên quan tới bất nhất nhãn, trần accuracy, độ lệch và phương sai.

## 1.1. Bối cảnh thị trường tuyển dụng trực tuyến ở Việt Nam (giữ nguyên)
## 1.2. Vấn đề nhãn ngành nghề nhiễu và tin không công bố lương
> Hướng: không nêu công thức IR ở đây.
- [1.2-1] [giữ] Nhãn ngành không nhất quán: cùng loại công việc mang nhãn khác nhau tùy người đăng.
- [1.2-2] [giữ] Ví dụ 75 tin "kinh doanh bất động sản" (33 kinh doanh – bán hàng, 29 xây dựng – bất động sản) và 5 tin "quản trị website".
- [1.2-3] [thêm] Mức độ của vấn đề này được đo ở mục 3.3.6.
- [1.2-4] [giữ] Hai ý về tin không công bố lương (71,5 %; 58,6–76,5 % theo ngành).
## 1.3. Mô tả bài toán (giữ nguyên, kể cả 1.3.1–1.3.5)
## 1.4. Các công trình liên quan (giữ nguyên)
## 1.5. Những thách thức của đề tài
- [1.5-1] [giữ] Lệch lớp 28,9 lần; vì vậy dùng macro-F1.
- [1.5-2] [bỏ] Mô hình chốt nhầm du lịch – nhà hàng với kinh doanh – bán hàng 105 lần trên dev.
- [1.5-3] [thêm] Cùng nội dung công việc có thể mang nhiều nhãn; nhiều ngành giáp ranh về nội dung.
- [1.5-4] [thêm] Khi nhãn không nhất quán, một phần lỗi đến từ dữ liệu, nên cần đo mức bất nhất trước khi đọc kết quả.
- [1.5-5] [giữ] Lương lệch phải và tin dài (PhoBERT cắt 67,4 % tin train ở 256 token).
## 1.6. Mục tiêu của đề tài
- [1.6-1] [giữ] Năm mục tiêu cụ thể (1)–(5).
- [1.6-2] [thêm, tùy chọn — đề xuất không thêm] (6) đo mức bất nhất của nhãn ngành theo các tập trường đầu vào. Nếu thêm, Bảng 5.1 thêm một dòng.
## 1.7. Đối tượng và phạm vi nghiên cứu (giữ nguyên)
## 1.8. Phương pháp nghiên cứu (giữ nguyên)
## 1.9. Những đóng góp của đề tài
- [1.9-1] [giữ] Mô hình đa nhiệm CafeBERT + RNN, số dev/test/VietJobs-37K.
- [1.9-2] [giữ] So sánh năm bộ mã hóa.
- [1.9-3] [giữ] Ngành chỉ giải thích 3,2 % biến thiên log-lương (mục 3.3.3).
- [1.9-4] [sửa] Trên train, ít nhất 18,93 % số tin trái nhãn với một tin cùng nội dung ba trường chính; bộ đoán chỉ đọc ba trường không vượt accuracy 0,8107 (mục 3.3.6). Không gọi đây là trần của mô hình 11 trường.
- [1.9-5] [giữ] Giao thức chống rò rỉ.
## 1.10. Cấu trúc khóa luận
- [1.10-1] [sửa nếu đổi số mục] Câu về Chương 3 nhắc thêm phép đo bất nhất nhãn.
