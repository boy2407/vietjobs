[← Chương 4](05-chuong-4-thuc-nghiem.md) · [Bảng điều khiển](00-index.md) · [Tài liệu tham khảo →](08-tai-lieu-tham-khao.md)

# CHƯƠNG 5. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

---

> **Nguồn số liệu:**
> - Mô hình chốt `dl-mtl-cafebert-rnn-sal17chunk-h256-s42`: `metrics.json` (dev, 2.422 tin), `metrics_test.json` (test, 6.056 tin), `external_37k/metrics.json` (VietJobs-37K).
> - Mục tiêu và lựa chọn mô hình: `docs/adr/0001-mo-hinh-chot.md`; `artifacts/dl-mtl-bamibert-rnn-sal17chunk-h256-s42/metrics.json`.
> - So sánh với dò tuyến tính và mốc không dùng mô hình: dòng `probe-cafebert-cat-sal17chunk`, `probe-cafebert-sal-sal17chunk` trong `docs/04-results.md`; `artifacts/eda/floors-sal17-11c.json`.
> - F1 từng lớp: Bảng 4.12. Cặp ngành nhầm nhiều nhất: Bảng 4.13.
> - Độ lệch chuẩn của đầu Dense: `artifacts/eda/variance-v3.json`.
> - Gần trùng: mục 4.8.2; `tasks/T21-trung-gan-test-train.md`. Tin thiếu trường phụ: `tasks/T30-mtl-rnn-h256.md`.
> - Các số còn lại trỏ về bảng của Chương 4.

Chương này nêu ba điều: đề tài đã làm được gì, mô hình còn những hạn chế nào đã được đo,
và nên làm gì tiếp theo.

## 5.1. Kết luận

### 5.1.1. Kết quả đạt được

Đề tài xây dựng một mô hình học sâu làm đồng thời hai việc: xếp tin tuyển dụng vào 16 nhóm ngành và
ước lượng mức lương. Mô hình lấy vectơ từ CafeBERT (giữ nguyên, không huấn luyện lại), đưa qua một
tầng RNN dùng chung, rồi tách thành hai đầu ra: một cho ngành, một cho lương.

Kết quả chính:

- **Ngành:** macro-F1 0,6262 trên tập test (0,6425 trên dev).
- **Lương:** sai số trung bình (MAE) 3,847 triệu đồng trên test (3,480 triệu trên dev).
- **Bộ dữ liệu ngoài VietJobs-37K:** macro-F1 0,6291 và MAE 5,994 triệu đồng. Bộ này chỉ có ba cột
  văn bản, nên kết quả phân loại giữ được còn sai số lương tăng rõ.

Mô hình tốt hơn hai mốc so sánh. So với dò tuyến tính trên cùng vectơ CafeBERT, macro-F1 cao hơn
0,0482 và MAE thấp hơn 0,72 triệu đồng. Các phép so sánh cũng cho thấy: CafeBERT cho macro-F1 cao
nhất trong năm bộ mã hóa với cả đầu Dense và đầu RNN, BamiBERT ở mức tương đương; đầu RNN tốt hơn
đầu Dense ở cả năm bộ mã hóa; mô hình đa nhiệm làm được cả hai bài toán mà không kém hai mô hình đơn
nhiệm của CafeBERT; và chia tin dài thành các đoạn giúp CafeBERT tăng 0,0064 macro-F1.

### 5.1.2. Đối chiếu với mục tiêu

**Bảng 5.1: Đối chiếu sáu mục tiêu ở mục 1.6**

| Mục tiêu | Kết quả |
|---|---|
| (1) Biểu diễn tin bằng vectơ ngữ cảnh | Đạt: năm bộ mã hóa, giữ nguyên |
| (2) So sánh năm bộ mã hóa cùng cấu hình | Đạt: CafeBERT cao nhất về macro-F1, BamiBERT tương đương |
| (3) So sánh đầu Dense và đầu RNN | Đạt: RNN tốt hơn ở cả năm bộ mã hóa |
| (4) So sánh học đơn nhiệm và đa nhiệm | Đạt: chọn đa nhiệm CafeBERT với thân RNN |
| (5) So với mốc không dùng mô hình và dò tuyến tính | Đạt: hơn cả hai |
| (6) Đánh giá trên test và VietJobs-37K | Đạt: test 0,6262; VietJobs-37K 0,6291 |

## 5.2. Hạn chế

Các hạn chế được xếp theo nguồn gốc. Mỗi mục nêu hạn chế, con số đo được, và ảnh hưởng
của nó tới kết quả.

### 5.2.1. Nhãn ngành

Hiệu quả phân loại chưa đồng đều giữa các ngành. F1 trên dev trải từ 0,158 (nhóm nghề khác) tới
0,903 (tài chính – kế toán) và không đi theo cỡ ngành: hai ngành nhỏ là nông nghiệp – năng lượng và
ngôn ngữ – dịch thuật đạt 0,698 và 0,732, còn ngành lớn nhất là kinh doanh – bán hàng chỉ đạt 0,570
(Bảng 4.12).

Thấp nhất là nhóm nghề khác, lớp gần như không học được. Lớp này không có từ nào đặc trưng trong
tiêu đề, nên các tin của nó không có nội dung chung để mô hình bám vào. Riêng lớp này kéo macro-F1
của mô hình chốt trên dev từ 0,6764 xuống 0,6425.

Phần lỗi còn lại dồn vào vài cặp ngành gần nhau về nội dung. Riêng cặp du lịch – nhà hàng và cặp
kinh doanh – bán hàng có 105 lỗi trên dev (Bảng 4.13). Các kết quả này đặt ra nhu cầu rà soát ranh
giới giữa các nhóm ngành và đánh giá chất lượng nhãn bằng một nguồn độc lập trong các nghiên cứu
tiếp theo.

### 5.2.2. Nhãn và đầu vào của lương

- Lương có đuôi dài và có thể sai đơn vị: 1.948 tin có lương cao bất thường theo quy tắc IQR được
  giữ nguyên. Trên test, RMSE tăng từ 7,284 lên 10,911 triệu đồng, trong khi tỷ lệ tin đoán lệch
  không quá 20 % gần như không đổi (60,5 % và 60,3 %), nên sai số lớn tập trung ở một số ít tin bị
  đoán lệch xa.
- Lương phụ thuộc vào các trường phụ: khi tin chỉ có tiêu đề, mô tả và yêu cầu, MAE trên dev tăng từ
  3,480 lên 5,046 triệu đồng; VietJobs-37K chỉ có ba cột này và có MAE 5,994 triệu đồng.
- Mô hình chỉ học trên tin có công bố lương: trên tệp gốc, 71,5 % tin có công bố lương, dao động từ
  58,6 % đến 76,5 % theo ngành, nên kết quả chỉ đúng với nhóm tin này.

### 5.2.3. Xử lý dữ liệu

- **Hàm che lương còn sót.** Hàm che bỏ sót số không có đơn vị (8.000.000) và số viết tắt
  như 12m. Vì vậy 188 tin (0,62 %) vẫn lộ mức lương trong văn bản. Ảnh hưởng nhỏ: MAE
  trên dev chỉ đổi từ 3,480 thành 3,488 triệu đồng (mục 4.8.3).
- **Tin gần trùng nằm ở cả hai tập.** Bước làm sạch chỉ bỏ tin trùng khớp, không bỏ tin
  gần trùng. 11,6 % tin dev và 11,7 % tin test gần trùng với một tin train. Trên nhóm tin
  dev này, macro-F1 chỉ 0,4747, so với 0,6551 trên phần còn lại (mục 4.8.2).

### 5.2.4. Mô hình

- **Đầu RNN chỉ chạy một lần.** Chưa biết điểm của mô hình chốt dao động bao nhiêu khi đổi hạt giống
  ngẫu nhiên. Đầu Dense đã chạy 5 lần, và độ lệch chuẩn macro-F1 của nó nằm trong khoảng
  0,0023–0,0068.
- **Đầu lương quá khớp.** MAE trên dev gấp 3,3 lần trên train. Đầu lương học thuộc nhiều chi tiết
  của tin train mà không áp dụng được cho tin mới.
- **Bộ mã hóa được giữ đóng băng.** Chỉ phần đầu mạng được huấn luyện, nên đề tài chưa biết tinh
  chỉnh bộ mã hóa trên tin tuyển dụng thay đổi kết quả đến đâu.
- **So sánh đơn nhiệm và đa nhiệm với đầu RNN chưa tách bạch.** Mô hình đa nhiệm dùng đầu RNN cỡ
  lớn, còn mô hình đơn nhiệm dùng cỡ nhỏ (mục 4.2.2), nên phần chênh lệch giữa hai cách học không
  chỉ do học đa nhiệm.

## 5.3. Hướng phát triển

Mỗi hướng nhắm vào một hạn chế ở mục 5.2, theo đúng thứ tự của các tiểu mục đó.

1. Xem lại nhóm nghề khác: gán các tin của lớp này vào ngành gần nhất, hoặc tách lớp này khỏi bài
   toán phân loại (mục 5.2.1).
2. Xem lại ranh giới giữa các ngành gần nhau, bắt đầu từ năm cặp trong Bảng 4.13, và rà soát chất
   lượng nhãn của các cặp này bằng một nguồn đánh giá độc lập (mục 5.2.1).
3. Cải thiện các ngành có F1 thấp, như y tế – dược (0,533) và kỹ thuật điện – điện tử (0,509), bằng
   các phương pháp học dành cho lớp ít mẫu (mục 5.2.1).
4. Kiểm tra các nhãn lương ở hai đầu, sửa tin sai đơn vị trước khi huấn luyện, và đo lại sai số trên
   các tin lương cao (mục 5.2.2).
5. Huấn luyện thêm trên tin chỉ có tiêu đề, mô tả và yêu cầu, để mô hình bớt phụ thuộc vào trường
   phụ (mục 5.2.2).
6. Đánh giá ảnh hưởng của từng nhóm trường đầu vào bằng cách bỏ lần lượt từng nhóm, mở rộng phép bỏ
   tám trường phụ ở mục 4.9 (mục 5.2.2).
7. Mở rộng hàm che lương cho số không có đơn vị và số viết tắt (mục 5.2.3).
8. Chia dữ liệu theo nhóm tin gần trùng thay vì chỉ theo tin trùng khớp (mục 5.2.3).
9. Chạy lại mô hình chốt và các đầu RNN nhiều lần, như đã làm với đầu Dense, để đo độ dao động của
   điểm (mục 5.2.4).
10. Thêm điều chuẩn cho đầu lương để thu hẹp khoảng cách train–dev của MAE (mục 5.2.4).
11. Tinh chỉnh bộ mã hóa thay vì giữ nguyên, và so sánh đơn nhiệm với đa nhiệm trên cùng cỡ đầu RNN
    (mục 5.2.4).

---

[← Chương 4](05-chuong-4-thuc-nghiem.md) · [Bảng điều khiển](00-index.md) · [Tài liệu tham khảo →](08-tai-lieu-tham-khao.md)
