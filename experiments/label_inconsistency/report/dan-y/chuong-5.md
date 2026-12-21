# Dàn ý chỉnh sửa Chương 5. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

Nguồn: Google Doc (xuất 2026-12-21, sửa lần cuối 2026-12-21T03:08:07Z; connector không trả revisionId), bản gốc: ../doc/doc.txt. Đề xuất theo ../huong-dan-chinh-sua.md.

Cách đọc: [giữ] không đổi · [sửa] đổi nội dung · [thêm] ý mới · [bỏ] xóa · [chuyển] dời đi chỗ khác. Mục ghi "(giữ nguyên)" không có ý nào đổi.
Sửa như dàn ý của /dan-y: xóa, thêm, kéo dòng; ghi "> Hướng: ..." dưới đề mục.

> Hướng chung: chỉ đổi những ý liên quan tới bất nhất nhãn, trần accuracy, độ lệch và phương sai.

> Lưu ý: Doc có 5.1.1 và 5.1.2; repo docs/bao-cao/06-chuong-5-he-thong.md chỉ có 5.1. Hai bản đang lệch đề mục (Rule 15).

## 5.1. Kết luận
### 5.1.1. Kết quả đạt được
- [5.1.1-1] [giữ] Mô hình CafeBERT + RNN đa nhiệm; số test, dev, VietJobs-37K; hơn dò tuyến tính; RNN hơn Dense; cắt đoạn +0,0064.
- [5.1.1-2] [thêm] Một câu: trong các nhóm tin cùng nội dung ba trường chính, khoảng 43 % số tin trái nhãn đa số của nhóm.
### 5.1.2. Đối chiếu với mục tiêu
- [5.1.2-1] [giữ] [Bảng 5.1] Năm mục tiêu. Thêm dòng (6) chỉ khi 1.6 thêm mục tiêu.
## 5.2. Hạn chế
### 5.2.1. Nhãn ngành
- [5.2.1-1] [giữ] Nhóm nghề khác F1 0,158; kéo macro-F1 dev từ 0,6764 xuống 0,6425.
- [5.2.1-2] [giữ] Các ngành gần nhau: 105 lỗi của cặp du lịch – nhà hàng / kinh doanh – bán hàng (Bảng 4.13).
- [5.2.1-3] [sửa] Nhãn không nhất quán theo nội dung công việc: ít nhất 18,93 % tin trái nhãn với tin cùng ba trường; bộ đoán ba trường không vượt 0,8107; trần 11 trường 0,9762 gần như không ràng buộc (94,35 % tin không có bản trùng); mô hình đạt 0,6805 trên train nên còn phần sai do mô hình. Bỏ "mức cao nhất mà dữ liệu cho phép" và "cách mốc này 0,1275".
### 5.2.2. Nhãn và đầu vào của lương (giữ nguyên)
### 5.2.3. Xử lý dữ liệu (giữ nguyên)
### 5.2.4. Mô hình
- [5.2.4-1] [giữ] RNN chạy một lần.
- [5.2.4-2] [sửa nhẹ] Đầu lương có dấu hiệu quá khớp: MAE dev gấp 3,3 lần train.
## 5.3. Hướng phát triển
- [5.3-1] [giữ] Hướng 1, 2, 4–9.
- [5.3-2] [sửa] Hướng 3: "nhắm vào phần sai trên train của bài toán ngành" thay "phần độ lệch".
- [5.3-3] [thêm] Kiểm tra thủ công một mẫu nhóm tin xung đột nhãn, đo đồng thuận giữa hai người gán nhãn (mục 5.2.1).
- [5.3-4] [thêm] Bỏ lần lượt từng nhóm trường phụ khi huấn luyện để đo đóng góp cho bài toán ngành (mục 5.2.1).
