# Dàn ý chỉnh sửa Chương 3. DỮ LIỆU VÀ HỆ THỐNG ĐỀ XUẤT

Nguồn: Google Doc (xuất 2026-12-21, sửa lần cuối 2026-12-21T03:08:07Z; connector không trả revisionId), bản gốc: ../doc/doc.txt. Đề xuất theo ../huong-dan-chinh-sua.md.

Cách đọc: [giữ] không đổi · [sửa] đổi nội dung · [thêm] ý mới · [bỏ] xóa · [chuyển] dời đi chỗ khác. Mục ghi "(giữ nguyên)" không có ý nào đổi.
Sửa như dàn ý của /dan-y: xóa, thêm, kéo dòng; ghi "> Hướng: ..." dưới đề mục.

> Hướng chung: chỉ đổi những ý liên quan tới bất nhất nhãn, trần accuracy, độ lệch và phương sai.

> Lưu ý: dàn ý ngày 2026-12-09 (tasks/dan-y/chuong-3.md) ghi "Không bao giờ ghi lại: nhóm tin giống nhau trên 11 cột nhưng khác nhãn (507 nhóm / 1.034 tin)". Ý [3.3.6-5] dùng lại số này. Tác giả xác nhận trước khi viết.

## 3.1. Nguồn dữ liệu và kiểm toán dữ liệu (giữ nguyên)
## 3.2. Tiền xử lý dữ liệu (giữ nguyên, kể cả 3.2.1–3.2.3)
## 3.3. Phân tích khám phá dữ liệu
- [3.3-1] [sửa] Câu phạm vi đầu mục: thêm ngoại lệ thứ hai, mục 3.3.6 đo trên train.
### 3.3.1. Độ lệch lớp (giữ nguyên)
### 3.3.2. Phân bố mức lương (giữ nguyên)
### 3.3.3. Lương theo ngành và theo kinh nghiệm (giữ nguyên)
### 3.3.4. Tỷ lệ công bố lương theo ngành (giữ nguyên)
### 3.3.5. Độ dài văn bản và tỷ lệ bị cắt theo từng bộ mã hóa (giữ nguyên)
### 3.3.6. Mức độ bất nhất nhãn ngành và giới hạn accuracy thực nghiệm
> Hướng: mục mới. Văn bản đầy đủ ở ../huong-dan-chinh-sua.md mục 4.2. Có thể chia 3.3.6.1–3.3.6.5 hoặc viết liền; đề xuất viết liền vì các mục 3.3.x khác không có tiểu mục.
- [3.3.6-1] [thêm] Phạm vi: train 21.801 tin; không đọc dev, test; không bỏ tin trùng trước khi đo.
- [3.3.6-2] [thêm] Mục đích: nhãn nhất quán tới đâu giữa tin cùng nội dung; số trường ảnh hưởng ra sao tới khả năng thấy bất nhất.
- [3.3.6-3] [thêm] Thiết kế: tiền xử lý của mô hình chốt (che lương, không tách từ); bốn cấu hình lồng nhau + chuỗi 11 trường sau tách token CafeBERT (cắt đoạn 512, không bỏ token); gom khi giống hệt; công thức (2.7)–(2.9).
- [3.3.6-4] [thêm] [Bảng 3.x] Số nhóm, nhóm nhiều nhãn, tin thuộc nhóm lặp, IR, trần, IR có điều kiện cho năm cấu hình (30,12 → 21,28 → 18,93 → 2,38 → 2,38 %).
- [3.3.6-5] [thêm] [Hình 3.x, 3.y, tùy chọn] IR và tỷ lệ tin thuộc nhóm lặp theo cấu hình.
- [3.3.6-6] [thêm] Thêm mô tả giảm IR nhiều nhất (30,12 → 21,28 %); thêm yêu cầu giảm 2,35 điểm.
- [3.3.6-7] [thêm] 11 trường: thêm 8.374 nhóm một tin; tin thuộc nhóm lặp từ 44,06 % còn 5,65 %.
- [3.3.6-8] [thêm] IR có điều kiện giữ khoảng 42–43 %: IR giảm vì ít nhóm để so, không vì nhãn tốt hơn.
- [3.3.6-9] [thêm] Cách hiểu khác: tám trường phụ có thể tách tin khác nghề thật; số liệu không phân biệt được. Bước làm sạch 17 cột đã kéo thấp IR ở 11 trường.
- [3.3.6-10] [thêm] Vì vậy dùng ba trường để đánh giá độ nhất quán: trần 0,8107 cho bộ đoán chỉ đọc ba trường. Trần đúng đầu vào mô hình 0,9762, gần như không ràng buộc.
- [3.3.6-11] [thêm] Giới hạn của phép đo: tin duy nhất có IC = 0; bất nhất ≠ sai; phụ thuộc tập trường; đo trên train; không suy ra trần macro-F1.
### 3.3.7. Từ đặc trưng của tiêu đề theo ngành (đổi số từ 3.3.6, nội dung giữ nguyên)
## 3.4. Mô tả hệ thống (giữ nguyên)
