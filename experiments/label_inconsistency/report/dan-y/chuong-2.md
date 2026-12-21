# Dàn ý chỉnh sửa Chương 2. CƠ SỞ LÝ THUYẾT

Nguồn: Google Doc (xuất 2026-12-21, sửa lần cuối 2026-12-21T03:08:07Z; connector không trả revisionId), bản gốc: ../doc/doc.txt. Đề xuất theo ../huong-dan-chinh-sua.md.

Cách đọc: [giữ] không đổi · [sửa] đổi nội dung · [thêm] ý mới · [bỏ] xóa · [chuyển] dời đi chỗ khác. Mục ghi "(giữ nguyên)" không có ý nào đổi.
Sửa như dàn ý của /dan-y: xóa, thêm, kéo dòng; ghi "> Hướng: ..." dưới đề mục.

> Hướng chung: chỉ đổi những ý liên quan tới bất nhất nhãn, trần accuracy, độ lệch và phương sai.

## 2.1. Biểu diễn văn bản bằng mô hình ngôn ngữ tiền huấn luyện (giữ nguyên)
## 2.2. Các kiến trúc đầu mạng (giữ nguyên)
## 2.3. Hàm mất mát và cách làm mịn dữ liệu trước khi học (giữ nguyên)
## 2.4. Đánh giá và chẩn đoán mô hình
### 2.4.1. Mốc so sánh: mô hình đối chứng (giữ nguyên)
### 2.4.2. Độ lệch và phương sai
- [2.4.2-1] [giữ] Độ lệch là phần sai trên train (thiếu khớp); phương sai là phần sai tăng thêm trên tin chưa thấy (quá khớp).
- [2.4.2-2] [giữ] Cách sửa ngược nhau cho hai trường hợp.
- [2.4.2-3] [sửa] Khoảng từ trần accuracy thực nghiệm (mục 2.4.4) tới điểm train là chỉ báo gần đúng cho độ lệch, không bằng độ lệch lý thuyết vì trần đo trên chính train. Bỏ cụm "điểm cao nhất mà nhãn hiện có cho phép".
- [2.4.2-4] [giữ] Khoảng train–dev; mức giảm theo epoch; độ dao động theo seed là đại lượng riêng.
### 2.4.3. Phân tích lỗi, nhãn sai và lệch dữ liệu
- [2.4.3-1] [giữ] Ma trận nhầm lẫn, F1 theo ngành.
- [2.4.3-2] [sửa] Đề tài không sửa nhãn; nhóm xung đột chỉ bị bỏ ở bước làm sạch (3.2.1); mức bất nhất của nhãn đo ở mục 3.3.6 (thay "trần do nhãn được đo ở mục 4.6").
- [2.4.3-3] [giữ] Lệch dữ liệu; chấm trên VietJobs-37K.
### 2.4.4. Mức độ bất nhất nhãn và giới hạn accuracy thực nghiệm
> Hướng: mục mới. Không đưa số VietJobs vào. Văn bản đầy đủ ở ../huong-dan-chinh-sua.md mục 4.1.
- [2.4.4-1] [thêm] Nhãn nhiễu: nhãn quan sát khác nhãn đúng; nguồn gồm sai sót, thiếu thông tin, lớp chủ quan [27].
- [2.4.4-2] [thêm] Nhãn bất nhất: hai mẫu cùng đầu vào khác nhãn; không đồng nghĩa với nhãn sai.
- [2.4.4-3] [thêm, chuyển từ 4.6] Định nghĩa của Liu và Setiono [24]: công thức (2.7) IC_g và (2.8) IR; nhóm một mẫu vẫn tính vào N.
- [2.4.4-4] [thêm, chuyển từ 4.6] Chứng minh ngắn: bộ phân loại tất định đúng tối đa max_c n_{g,c} mẫu mỗi nhóm; công thức (2.9) Acc_max = 1 − IR; bộ đoán đa số đạt đúng mức này [25]. Ghi rõ (2.9) là hệ quả đề tài suy ra.
- [2.4.4-5] [thêm] Thêm đặc trưng làm nhóm vỡ nhỏ; IR không tăng, Acc_max không giảm (max của tổng ≤ tổng các max).
- [2.4.4-6] [thêm] Cần báo kèm độ phủ trùng và IR có điều kiện.
- [2.4.4-7] [thêm] Ba giới hạn: chỉ thấy bất nhất trong nhóm trùng; đo trên chính tập, không phải sai số Bayes [28]; chỉ là giới hạn accuracy, không suy ra trần macro-F1.
### 2.4.5. Chiến lược cải thiện trực giao (đổi số từ 2.4.4, nội dung giữ nguyên)

## Tài liệu tham khảo
- [thêm] [27] Frénay & Verleysen 2014, IEEE TNNLS 25(5):845–869.
- [thêm] [28] Ishida et al. 2023, ICLR, arXiv:2202.00395.
