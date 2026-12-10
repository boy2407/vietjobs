[← Chương 4](05-chuong-4-thuc-nghiem.md) · [Bảng điều khiển](00-index.md) · [Tài liệu tham khảo →](08-tai-lieu-tham-khao.md)

# CHƯƠNG 5. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

---

> **Nguồn số liệu:**
> - Mô hình chốt `dl-mtl-cafebert-rnn-sal17chunk-h256-s42`: `metrics.json` (dev, 2.422 tin; `best_epoch` 19, `best_epoch_sal` 78), `metrics_test.json` (test, 6.056 tin), `external_37k/metrics.json` (VietJobs-37K).
> - Phương án tương đương và quy tắc hòa: `docs/adr/0001-mo-hinh-chot.md`; `artifacts/dl-mtl-bamibert-rnn-sal17chunk-h256-s42/metrics.json`.
> - Dò tuyến tính: dòng `probe-cafebert-cat-sal17chunk`, `probe-cafebert-sal-sal17chunk` trong `docs/04-results.md`. Mốc không dùng mô hình: `artifacts/eda/floors-sal17-11c.json`.
> - Độ dao động của đầu Dense: `artifacts/eda/variance-v3.json`. Cỡ lớp trên dev: `artifacts/eda/ch3-v3.json`.
> - Trần do nhãn: `artifacts/eda/t24-ceiling.json`. Nhóm tin xung đột nhãn và tỷ lệ lỗi: mục 4.8.1.
> - Gần trùng: `tasks/T21-trung-gan-test-train.md` (`near_dup_{dev,test}-splits-sal17-11c.json`, `near_dup_dev_score-splits-sal17-11c.json`; các tệp này không có trên máy này).
> - Tin thiếu trường phụ: nhật ký `tasks/T30-mtl-rnn-h256.md` (2026-12-02).
> - Các số còn lại trỏ về bảng của Chương 4.

Chương này tóm tắt những gì đề tài đã làm được, đối chiếu với năm mục tiêu đặt ra ở
mục 1.6, nêu các giới hạn đã đo được của kết quả và các hướng làm tiếp.

## 5.1. Kết luận

### 5.1.1. Kết quả đạt được

Đề tài xây dựng được một mô hình học sâu làm cả hai bài toán: phân loại tin tuyển dụng
vào 16 nhóm ngành và ước lượng mức lương. Mô hình dùng vectơ của CafeBERT, giữ đóng
băng, đưa qua một thân RNN 256 nút dùng chung rồi tách thành hai đầu ra. Trên dev, mô
hình đạt macro-F1 0,6425 và MAE 3,480 triệu đồng. Trên test, hai con số này là 0,6262
và 3,847 triệu đồng (Bảng 4.10).

Mô hình được chọn bằng điểm trên dev. Trong năm mô hình đa nhiệm cùng cấu hình, mô hình
dùng CafeBERT có điểm cao nhất ở cả hai bài toán. Các mô hình đơn nhiệm tốt nhất đạt
điểm gần bằng nó, nhưng phải dùng hai mô hình mới làm được hai bài toán. Đề tài coi
chênh lệch macro-F1 dưới 0,008 là ngang nhau, nên chọn một mô hình đa nhiệm cho gọn.
BamiBERT có điểm sát nhất với mô hình chốt (0,6420 và 3,510 triệu), nên được ghi là
phương án thay thế (mục 4.5.2).

So với các mốc trên cùng dev, mô hình chốt hơn rõ (Bảng 4.11). Luôn đoán lớp lớn nhất
chỉ cho macro-F1 0,0203, và luôn đoán trung vị lương cho MAE 5,586 triệu. Dò tuyến tính
trên cùng vectơ CafeBERT đạt 0,5943 và 4,20 triệu. Mô hình chốt hơn dò tuyến tính
0,0482 macro-F1 và giảm MAE 0,72 triệu. Như vậy phần đầu mạng phi tuyến đọc thêm được
thông tin mà một mô hình tuyến tính không lấy được.

Hai lựa chọn thiết kế được số đo ủng hộ. Thứ nhất, đầu RNN đọc chuỗi token hơn đầu
Dense ở cả năm bộ mã hóa: tăng 0,011–0,040 macro-F1 và giảm MAE 0,49–0,81 triệu
(Bảng 4.7). Thứ hai, chia tin dài thành đoạn thay vì cắt bỏ giúp CafeBERT tăng 0,0064
macro-F1, và cả 5 lần chạy đều tăng (Bảng 4.6).

### 5.1.2. Đối chiếu với mục tiêu

Bảng 5.1 đối chiếu năm mục tiêu cụ thể ở mục 1.6 với kết quả.

**Bảng 5.1: Đối chiếu mục tiêu và kết quả**

| Mục tiêu | Mức đạt | Kết quả đo được | Mục |
|---|---|---|---|
| (1) Biểu diễn tin tuyển dụng bằng vectơ ngữ cảnh | Đạt | Năm bộ mã hóa giữ đóng băng; mô hình chốt dùng trung bình bốn lớp cuối của CafeBERT | 3.4 |
| (2) So sánh năm bộ mã hóa trên cùng cấu hình | Đạt | Đầu Dense: CafeBERT cao nhất, 0,6296 ± 0,0023; đầu RNN: CafeBERT 0,6406, BamiBERT 0,6402 | 4.4, 4.5 |
| (3) Thử Dense, RNN, đa nhiệm và chọn trên dev | Đạt | Đa nhiệm RNN CafeBERT: 0,6425; 3,480 triệu | 4.5.2 |
| (4) Đối chiếu với mốc không dùng mô hình và đầu Dense trên cùng vectơ | Đạt | Hơn mốc 0,6222 macro-F1; hơn đầu Dense CafeBERT 0,0129 macro-F1; hơn dò tuyến tính 0,0482 | 4.5.1, 4.7.3 |
| (5) Đánh giá mô hình chốt trên test và VietJobs-37K | Đạt | Test: 0,6262; 3,847 triệu. VietJobs-37K: 0,6291; 5,994 triệu | 4.7.2, 4.9 |

Cả năm mục tiêu đều đạt. Riêng mục tiêu (5), kết quả trên VietJobs-37K cho thấy giới hạn
của mô hình hơn là xác nhận nó; mục 5.2 nói rõ điều này.

## 5.2. Hạn chế

Mỗi hạn chế dưới đây là một giới hạn đã đo được của kết quả.

**Mô hình chốt chỉ chạy một lần.** Các đầu RNN và mô hình chốt chỉ chạy với một hạt
giống. Đầu Dense chạy 5 lần có độ lệch chuẩn 0,002–0,007 macro-F1. Nếu đầu RNN dao động
cỡ đó, khoảng cách 0,0005 giữa CafeBERT và BamiBERT không phân định được.

**Tập dev nhỏ.** Dev có 2.422 tin. Lớp nhỏ nhất, nhóm nghề khác, chỉ có 14 tin; ngôn
ngữ – dịch thuật và nông nghiệp – năng lượng – môi trường mỗi lớp có 19 tin. Với số tin
này, F1 của một lớp thay đổi đáng kể khi chỉ một vài tin đổi kết quả.

**Điểm test không giữ kín hoàn toàn.** Điểm test của mô hình chốt được mở sau khi đề tài
đã xem điểm test của phiên bản 100 nút và kết quả trên VietJobs-37K (mục 4.7.2). Việc
chọn mô hình vẫn dựa trên dev.

**Nhãn nhiễu đặt trần cho bài toán phân loại.** Trên train, luôn đoán nhãn đa số của mỗi
nội dung chỉ đạt macro-F1 0,8133; mô hình chốt còn cách mức này khoảng 0,17. Train có
507 nhóm tin giống hệt nhau nhưng khác nhãn, gồm 1.034 tin (4,7 %), và 93,9 % lỗi trên
dev nằm ở các cặp ngành có nhóm như vậy (mục 4.8.1).

**Mô hình phụ thuộc vào tám trường phụ.** Khi tin chỉ có tiêu đề, mô tả và yêu cầu, MAE
trên dev tăng từ 3,480 lên 5,046 triệu và macro-F1 giảm từ 0,6425 xuống 0,6234. Trên
VietJobs-37K, bộ chỉ có ba cột này, MAE là 5,994 triệu và R² trên log1p chỉ còn 0,093.
Nhãn ngành của bộ này lại qua một bảng quy đổi 60 về 16 nhóm chưa được duyệt (mục 4.9).

**Tin gần trùng giữa các tập.** 280 tin dev (11,6 %) và 710 tin test (11,7 %) gần trùng
một tin train, với độ tương đồng Jaccard từ 0,9. Hai tác động ngược chiều nhau. Nhãn
ngành của các cặp này phần lớn khác nhau, nên macro-F1 trên phần gần trùng chỉ 0,4747,
so với 0,6551 trên phần còn lại. Lương của các cặp này phần lớn bằng nhau, nên MAE trên
toàn dev (3,480 triệu) thấp hơn MAE trên phần còn lại (3,703 triệu).

**Một số ít tin bị đoán lương lệch xa.** RMSE tăng từ 7,284 triệu trên dev lên 10,911
triệu trên test, trong khi tỷ lệ tin sai không quá 20 % gần như giữ nguyên (60,5 % và
60,3 %). RMSE phạt nặng sai số lớn, nên phần tăng này đến từ một số ít tin bị đoán lệch
xa chứ không phải từ phần lớn các tin (Bảng 4.10).

**Phạm vi.** Mô hình chỉ học trên tin có công bố lương. Trên tệp gốc (47.707 tin), tỷ lệ
này là 71,5 %, nên mô hình chưa được kiểm tra trên các tin không công bố lương. Các bộ
mã hóa được giữ đóng băng, nên kết quả chưa phản ánh khả năng của chúng khi được tinh
chỉnh.

## 5.3. Hướng phát triển

Mỗi hướng dưới đây nhắm vào một hạn chế ở mục 5.2.

1. **Chạy thêm hạt giống** cho mô hình chốt và cho BamiBERT cùng cấu hình, để biết độ
   dao động của đầu RNN và xác định hai phương án có thật sự ngang nhau.
2. **Làm sạch nhãn ở các cặp ngành chồng lấn**, bắt đầu từ năm cặp trong Bảng 4.12: gộp
   hoặc gán lại nhãn cho các nhóm tin giống hệt nhau nhưng khác nhãn, nhằm nâng trần
   0,8133.
3. **Dừng huấn luyện riêng cho từng đầu ra.** Đầu ngành đạt tốt nhất ở epoch 19, còn đầu
   lương đến epoch 78 trên 80 vẫn còn cải thiện. Huấn luyện đầu lương lâu hơn có thể giảm
   thêm MAE.
4. **Làm mô hình chịu được tin thiếu trường phụ**, ví dụ huấn luyện cả trên các bản tin
   chỉ giữ tiêu đề, mô tả và yêu cầu, để mô hình dùng được cho các nguồn như VietJobs-37K.
5. **Tinh chỉnh bộ mã hóa** thay vì giữ đóng băng, cho phép bộ mã hóa thích nghi với văn
   bản tin tuyển dụng.
6. **Duyệt bảng quy đổi 60 về 16 nhóm** của VietJobs-37K, rồi chấm lại mô hình chốt trên
   bộ này.

---

[← Chương 4](05-chuong-4-thuc-nghiem.md) · [Tài liệu tham khảo →](08-tai-lieu-tham-khao.md)
