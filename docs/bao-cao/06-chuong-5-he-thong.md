[← Chương 4](05-chuong-4-thuc-nghiem.md) · [Bảng điều khiển](00-index.md) · [Tài liệu tham khảo →](08-tai-lieu-tham-khao.md)

# CHƯƠNG 5. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

---

> **Nguồn số liệu:**
> - Mô hình chốt `dl-mtl-cafebert-rnn-sal17chunk-h256-s42`: `metrics.json` (dev, 2.422 tin), `metrics_test.json` (test, 6.056 tin), `external_37k/metrics.json` (VietJobs-37K).
> - Mục tiêu và lựa chọn mô hình: `docs/adr/0001-mo-hinh-chot.md`; `artifacts/dl-mtl-bamibert-rnn-sal17chunk-h256-s42/metrics.json`.
> - So sánh với dò tuyến tính và mốc không dùng mô hình: dòng `probe-cafebert-cat-sal17chunk`, `probe-cafebert-sal-sal17chunk` trong `docs/04-results.md`; `artifacts/eda/floors-sal17-11c.json`.
> - F1 từng lớp: Bảng 4.12. Cặp ngành nhầm nhiều nhất: Bảng 4.13.
> - Trần do nhãn: `artifacts/eda/t24-ceiling.json`. Độ lệch chuẩn của đầu Dense: `artifacts/eda/variance-v3.json`.
> - Gần trùng: mục 4.8.2; `tasks/T21-trung-gan-test-train.md`. Tin thiếu trường phụ: `tasks/T30-mtl-rnn-h256.md`.
> - Các số còn lại trỏ về bảng của Chương 4.

Chương này nêu ba điều: đề tài đã làm được gì, mô hình còn những hạn chế nào đã được đo,
và nên làm gì tiếp theo.

## 5.1. Kết quả đạt được

Đề tài xây dựng một mô hình học sâu làm đồng thời hai việc: xếp tin tuyển dụng vào 16
nhóm ngành và ước lượng mức lương. Mô hình lấy vectơ từ CafeBERT (giữ nguyên, không
huấn luyện lại), đưa qua một tầng RNN dùng chung, rồi tách thành hai đầu ra: một cho
ngành, một cho lương.

Kết quả chính:

- **Ngành:** macro-F1 **0,6262** trên tập test (0,6425 trên dev).
- **Lương:** sai số trung bình (MAE) **3,847 triệu đồng** trên test (3,480 triệu trên dev).
- **Bộ dữ liệu ngoài VietJobs-37K:** macro-F1 0,6291. Bộ này chỉ có ba cột, nên đây là phép thử khả năng tổng quát hóa, không phải bằng chứng mô hình đã hoàn hảo.

Mô hình tốt hơn hai mốc so sánh. So với dò tuyến tính trên cùng vectơ CafeBERT, macro-F1
cao hơn 0,0482 và MAE thấp hơn 0,72 triệu đồng. Hai lựa chọn thiết kế cũng được số đo ủng
hộ: đầu RNN tốt hơn đầu Dense ở cả năm bộ mã hóa, và chia tin dài thành các đoạn giúp
CafeBERT tăng 0,0064 macro-F1.

**Bảng 5.1: Đối chiếu năm mục tiêu ở mục 1.6**

| Mục tiêu | Kết quả |
|---|---|
| (1) Biểu diễn tin bằng vectơ ngữ cảnh | Đạt: năm bộ mã hóa, giữ nguyên |
| (2) So sánh năm bộ mã hóa cùng cấu hình | Đạt: CafeBERT cao nhất ở cả hai đầu ra |
| (3) Thử Dense, RNN, đa nhiệm và chọn trên dev | Đạt: chọn đa nhiệm CafeBERT với thân RNN |
| (4) So với mốc không dùng mô hình và dò tuyến tính | Đạt: hơn cả hai |
| (5) Đánh giá trên test và VietJobs-37K | Đạt: test 0,6262; VietJobs-37K 0,6291 |

## 5.2. Hạn chế

Các hạn chế được xếp theo nguồn gốc. Mỗi mục nêu hạn chế, con số đo được, và ảnh hưởng
của nó tới kết quả.

### 5.2.1. Nhãn ngành

- **Nhóm nghề khác gần như không học được.** F1 chỉ 0,158 trên dev, thấp nhất trong 16
  lớp (Bảng 4.12). Riêng lớp này kéo macro-F1 của mô hình chốt trên dev từ 0,6764 xuống
  0,6425. Lớp này không có từ nào đặc trưng trong tiêu đề, nên các tin của nó không có
  nội dung chung để mô hình bám vào.
- **Các ngành gần nhau về nội dung.** Lỗi dồn vào vài cặp ngành. Riêng cặp du lịch – nhà
  hàng và cặp kinh doanh – bán hàng có 105 lỗi trên dev (Bảng 4.13).
- **Nhãn không nhất quán đặt ra một trần.** Trên train, các tin cùng nội dung ba cột chính
  không phải lúc nào cũng cùng nhãn. Đoán nhãn đa số của mỗi nội dung chỉ đạt accuracy
  0,8079, nên đây là mức cao nhất mà dữ liệu cho phép. Trần thật có thể còn thấp hơn, và
  mô hình chốt còn cách mốc này 0,1275 ngay trên train (mục 4.8.1).

### 5.2.2. Nhãn và đầu vào của lương

- **Lương có đuôi dài và có thể sai đơn vị.** 1.948 tin có lương cao bất thường theo quy
  tắc IQR. Đề tài giữ nguyên các tin này. Trên test, RMSE tăng từ 7,284 lên 10,911 triệu
  đồng, trong khi tỷ lệ tin đoán lệch không quá 20 % gần như không đổi (60,5 % và 60,3 %).
  Sai số lớn tập trung ở một số ít tin bị đoán lệch xa.
- **Lương phụ thuộc vào các trường phụ.** Khi tin chỉ có tiêu đề, mô tả và yêu cầu, MAE
  trên dev tăng từ 3,480 lên 5,046 triệu đồng. VietJobs-37K chỉ có ba cột này, và MAE của
  nó là 5,994 triệu đồng.
- **Chỉ học trên tin có công bố lương.** Trên tệp gốc, 71,5 % tin có công bố lương, và tỷ
  lệ này dao động từ 58,6 % đến 76,5 % theo ngành. Kết quả chỉ đúng với tin có công bố
  lương.

### 5.2.3. Xử lý dữ liệu

- **Hàm che lương còn sót.** Hàm che bỏ sót số không có đơn vị (8.000.000) và số viết tắt
  như 12m. Vì vậy 188 tin (0,62 %) vẫn lộ mức lương trong văn bản. Ảnh hưởng nhỏ: MAE
  trên dev chỉ đổi từ 3,480 thành 3,488 triệu đồng (mục 4.8.3).
- **Tin gần trùng nằm ở cả hai tập.** Bước làm sạch chỉ bỏ tin trùng khớp, không bỏ tin
  gần trùng. 11,6 % tin dev và 11,7 % tin test gần trùng với một tin train. Trên nhóm tin
  dev này, macro-F1 chỉ 0,4747, so với 0,6551 trên phần còn lại (mục 4.8.2).

### 5.2.4. Mô hình

- **Đầu RNN chỉ chạy một lần.** Chưa biết điểm của mô hình chốt dao động bao nhiêu khi
  chạy lại. Đầu Dense đã chạy 5 lần, và độ lệch chuẩn macro-F1 của nó nằm trong khoảng
  0,0023–0,0068.
- **Đầu lương quá khớp.** MAE trên dev gấp 3,3 lần trên train. Đầu lương học thuộc nhiều
  chi tiết của tin train mà không áp dụng được cho tin mới.

## 5.3. Hướng phát triển

Mỗi hướng nhắm vào một hạn chế ở mục 5.2, theo đúng thứ tự của các tiểu mục đó.

1. Xem lại nhóm nghề khác: gán các tin của lớp này vào ngành gần nhất, hoặc tách lớp này
   khỏi bài toán phân loại (mục 5.2.1).
2. Xem lại ranh giới giữa các ngành gần nhau, bắt đầu từ năm cặp trong Bảng 4.13 (mục 5.2.1).
3. Tinh chỉnh bộ mã hóa thay vì giữ nguyên, nhắm vào phần độ lệch của bài toán ngành (mục 5.2.1).
4. Kiểm tra các nhãn lương ở hai đầu, sửa tin sai đơn vị trước khi huấn luyện, và đo lại
   sai số trên các tin lương cao (mục 5.2.2).
5. Huấn luyện thêm trên tin chỉ có tiêu đề, mô tả và yêu cầu, để mô hình bớt phụ thuộc
   vào trường phụ (mục 5.2.2).
6. Mở rộng hàm che lương cho số không có đơn vị và số viết tắt (mục 5.2.3).
7. Chia dữ liệu theo nhóm tin gần trùng thay vì chỉ theo tin trùng khớp (mục 5.2.3).
8. Chạy lại mô hình chốt và các đầu RNN nhiều lần, như đã làm với đầu Dense, để đo độ
   dao động của điểm (mục 5.2.4).
9. Thêm điều chuẩn cho đầu lương để thu hẹp khoảng cách train–dev của MAE (mục 5.2.4).

---

[← Chương 4](05-chuong-4-thuc-nghiem.md) · [Bảng điều khiển](00-index.md) · [Tài liệu tham khảo →](08-tai-lieu-tham-khao.md)
