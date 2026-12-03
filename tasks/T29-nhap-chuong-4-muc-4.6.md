# Nháp mục 4.6 — Thử nghiệm xử lý nhãn nhiễu (T29)

Tác giả quyết định ngày 2026-12-03: tách phần B làm hai. Chương 3 (mục 3.2.2) giữ phần dữ liệu:
loại 5.220 tin, quy tắc không gán lại nhãn, mức trần, Bảng 3.4 (số nhóm mâu thuẫn trong train).
Mục 4.6 nhận phần kết quả: lỗi của mô hình trên các cặp lớp, kết quả bốn cách, lý do không chọn, hạn chế.

Nguồn số liệu:
- Lỗi trên dev theo cặp lớp: `artifacts/eda/t24-pairs.json` (`dl-cat-cafebert-rnn-sal17chunk-s42`).
- Bốn thử nghiệm: `artifacts/dl-cat-cafebert-dense-sal17chunk-t24{base,soft,sce,gce}-s4{2..6}/metrics.json`;
  điều chỉnh logit: `artifacts/eda/t24-logit-adjust.json`; tiêu chí, việc dừng T24.5: `tasks/T24-tran-nhan-11c.md`.

---

## Chương 4. CÀI ĐẶT THỬ NGHIỆM VÀ KẾT QUẢ

### 4.6. Thử nghiệm xử lý nhãn nhiễu

Mục này trình bày kết quả của bốn cách xử lý nhãn nhiễu ở mục 2.4. Cả bốn được thử trên CafeBERT với đầu Dense, mỗi cách 5 hạt giống, và được chấm trên tập dev.

Trước hết, lỗi của mô hình tập trung đúng ở các cặp lớp có nhiều nhóm tin mâu thuẫn trong train (Bảng 3.4). Trên tập dev, mô hình RNN đơn nhiệm trên CafeBERT nhầm du lịch – nhà hàng sang kinh doanh – bán hàng 74 lần và theo chiều ngược lại 36 lần. Đây là cặp có nhiều nhóm mâu thuẫn nhất, với 414 nhóm. Cặp marketing – truyền thông và thiết kế – nghệ thuật bị nhầm 29 lần theo một chiều và 16 lần theo chiều kia.

Mô hình gốc đạt macro-F1 trung bình 0,6296 trên tập dev. Nhãn mềm đạt 0,6300, chỉ hơn mô hình gốc 0,0004. SCE đạt 0,6233 và GCE đạt 0,6226, đều thấp hơn mô hình gốc. Điều chỉnh logit làm macro-F1 giảm mạnh, còn 0,4532.

Không cách nào đạt tiêu chí tăng ít nhất 0,01 đã đặt trước, nên cả bốn không được đưa vào mô hình chốt. Nhãn mềm không làm hại nhưng cũng không giúp: mức tăng 0,0004 nhỏ hơn nhiều so với tiêu chí. SCE và GCE làm macro-F1 giảm nhưng độ chính xác tăng: độ chính xác trung bình là 0,6703 với SCE và 0,6709 với GCE, so với 0,6634 của mô hình gốc. Nghĩa là hai hàm này dồn kết quả về các lớp đông và bỏ bớt các lớp nhỏ. Điều chỉnh logit thất bại vì tỷ lệ lớp bị bù hai lần: mô hình gốc đã học với trọng số lớp, nên trừ thêm tỷ lệ lớp khi dự đoán đẩy kết quả lệch hẳn sang các lớp nhỏ. Năm lớp nhỏ nhất chỉ chiếm 6,9 % số tin dev, nhưng sau điều chỉnh, trung bình 43,5 % số tin dev bị đoán vào năm lớp này, so với 9,3 % của mô hình gốc.

Các thử nghiệm này có ba hạn chế. Thứ nhất, chúng chỉ chạy trên đầu Dense; vì không cách nào vượt tiêu chí, chúng không được chạy tiếp trên đầu RNN của mô hình chốt. Thứ hai, tham số của SCE, GCE và hệ số τ giữ mặc định, không được tinh chỉnh. Thứ ba, mức trần và số nhóm mâu thuẫn được đo trên train; giả định là tập dev có cùng mức nhiễu, vì hai tập được chia ngẫu nhiên từ cùng dữ liệu.
