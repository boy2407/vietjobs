# Nháp phần thêm vào mục 3.2.2 — nhãn nhiễu: quy tắc, năm cặp lớp, bốn thử nghiệm (T29)

Tác giả yêu cầu ngày 2026-12-03 (phần B). Sau đó tách làm hai: kết quả, lý do không chọn và hạn chế chuyển sang mục 4.6
(`tasks/T29-nhap-chuong-4-muc-4.6.md`); 3.2.2 chỉ giữ phần dữ liệu.
Đoạn này thay câu cuối "Nhãn không bị sửa (mục 2.5.3)." của đoạn mức trần trong 3.2.2.

Nguồn số liệu:
- Năm cặp lớp: `scripts/t24_pairs.py` → `artifacts/eda/t24-pairs.json` (nhóm trong train theo ba trường
  chính; lỗi trên dev của `dl-cat-cafebert-rnn-sal17chunk-s42`).
- Bốn thử nghiệm: `artifacts/dl-cat-cafebert-dense-sal17chunk-t24{base,soft,sce,gce}-s4{2..6}/metrics.json`;
  điều chỉnh logit: `artifacts/eda/t24-logit-adjust.json`; tiêu chí và việc dừng T24.5: `tasks/T24-tran-nhan-11c.md`.

---

Đề tài đặt một quy tắc cho các xung đột còn lại: không gán lại nhãn. Mọi nhãn được giữ như người đăng tin đã chọn, để mọi cải thiện đến từ mô hình chứ không từ việc sửa dữ liệu. Vì vậy các tin chỉ trùng ba trường chính mà khác nhãn vẫn nằm trong tập huấn luyện.

Các xung đột tập trung ở một số cặp lớp. Bảng 3.4 liệt kê năm cặp có nhiều nhóm tin mâu thuẫn nhất trong train.

[BẢNG 3.4]
Bảng 3.4: Năm cặp lớp có nhiều nhóm tin mâu thuẫn nhất trong train
| Lớp A | Lớp B | Nhóm tin trong train mang cả hai nhãn |
| Du lịch – nhà hàng | Kinh doanh – bán hàng | 414 |
| Du lịch – nhà hàng | Sản xuất – lao động phổ thông | 304 |
| Marketing – truyền thông | Thiết kế – nghệ thuật | 294 |
| Kinh doanh – bán hàng | Sản xuất – lao động phổ thông | 281 |
| Kinh doanh – bán hàng | Marketing – truyền thông | 251 |

Đề tài thử bốn cách xử lý các xung đột còn lại mà không sửa nhãn (mục 2.4). Kết quả và lý do không chọn được trình bày ở mục 4.6.
