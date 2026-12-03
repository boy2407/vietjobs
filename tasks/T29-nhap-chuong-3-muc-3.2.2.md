# Nháp phần thêm vào mục 3.2.2 — nhãn nhiễu: quy tắc, năm cặp lớp, bốn thử nghiệm (T29)

Tác giả yêu cầu ngày 2026-12-03 (phần B): kết quả và lý do không chọn đặt ở Chương 3.
Đoạn này thay câu cuối "Nhãn không bị sửa (mục 2.5.3)." của đoạn mức trần trong 3.2.2.

Nguồn số liệu:
- Năm cặp lớp: `scripts/t24_pairs.py` → `artifacts/eda/t24-pairs.json` (nhóm trong train theo ba trường
  chính; lỗi trên dev của `dl-cat-cafebert-rnn-sal17chunk-s42`).
- Bốn thử nghiệm: `artifacts/dl-cat-cafebert-dense-sal17chunk-t24{base,soft,sce,gce}-s4{2..6}/metrics.json`;
  điều chỉnh logit: `artifacts/eda/t24-logit-adjust.json`; tiêu chí và việc dừng T24.5: `tasks/T24-tran-nhan-11c.md`.

---

Đề tài đặt một quy tắc cho các xung đột còn lại: không gán lại nhãn. Mọi nhãn được giữ như người đăng tin đã chọn, để mọi cải thiện đến từ mô hình chứ không từ việc sửa dữ liệu. Vì vậy các tin chỉ trùng ba trường chính mà khác nhãn vẫn nằm trong tập huấn luyện.

Các xung đột tập trung ở một số cặp lớp. Bảng 3.4 liệt kê năm cặp có nhiều nhóm tin mâu thuẫn nhất trong train, cùng số lần mô hình RNN đơn nhiệm trên CafeBERT nhầm giữa hai lớp đó trên tập dev. Cặp có nhiều nhóm mâu thuẫn nhất cũng là cặp mô hình nhầm nhiều nhất.

[BẢNG 3.4]
Bảng 3.4: Năm cặp lớp có nhiều nhóm tin mâu thuẫn nhất trong train
| Lớp A | Lớp B | Nhóm tin trong train mang cả hai nhãn | Lỗi trên dev: A sang B | Lỗi trên dev: B sang A |
| Du lịch – nhà hàng | Kinh doanh – bán hàng | 414 | 74 | 36 |
| Du lịch – nhà hàng | Sản xuất – lao động phổ thông | 304 | 28 | 7 |
| Marketing – truyền thông | Thiết kế – nghệ thuật | 294 | 29 | 16 |
| Kinh doanh – bán hàng | Sản xuất – lao động phổ thông | 281 | 22 | 27 |
| Kinh doanh – bán hàng | Marketing – truyền thông | 251 | 22 | 8 |

Trên dữ liệu này, đề tài thử bốn cách xử lý nhãn nhiễu ở mục 2.4, trên CafeBERT với đầu Dense, mỗi cách 5 hạt giống. Mô hình gốc đạt macro-F1 trung bình 0,6296 trên tập dev. Nhãn mềm đạt 0,6300, chỉ hơn mô hình gốc 0,0004. SCE đạt 0,6233 và GCE đạt 0,6226, đều thấp hơn mô hình gốc. Điều chỉnh logit làm macro-F1 giảm mạnh, còn 0,4532.

Không cách nào đạt tiêu chí tăng ít nhất 0,01 đã đặt trước, nên cả bốn không được đưa vào mô hình chốt. Nhãn mềm không làm hại nhưng cũng không giúp: mức tăng 0,0004 nhỏ hơn nhiều so với tiêu chí. SCE và GCE làm macro-F1 giảm nhưng độ chính xác tăng: độ chính xác trung bình là 0,6703 với SCE và 0,6709 với GCE, so với 0,6634 của mô hình gốc. Nghĩa là hai hàm này dồn kết quả về các lớp đông và bỏ bớt các lớp nhỏ. Điều chỉnh logit thất bại vì tỷ lệ lớp bị bù hai lần: mô hình gốc đã học với trọng số lớp, nên trừ thêm tỷ lệ lớp khi dự đoán đẩy kết quả lệch hẳn sang các lớp nhỏ. Năm lớp nhỏ nhất chỉ chiếm 6,9 % số tin dev, nhưng sau điều chỉnh, trung bình 43,5 % số tin dev bị đoán vào năm lớp này, so với 9,3 % của mô hình gốc.

Các thử nghiệm này có ba hạn chế. Thứ nhất, chúng chỉ chạy trên đầu Dense; vì không cách nào vượt tiêu chí, chúng không được chạy tiếp trên đầu RNN của mô hình chốt. Thứ hai, tham số của SCE, GCE và hệ số τ giữ mặc định, không được tinh chỉnh. Thứ ba, mức trần và số nhóm mâu thuẫn được đo trên train; giả định là tập dev có cùng mức nhiễu, vì hai tập được chia ngẫu nhiên từ cùng dữ liệu.
