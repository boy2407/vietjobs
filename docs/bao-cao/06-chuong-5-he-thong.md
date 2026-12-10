[← Chương 4](05-chuong-4-thuc-nghiem.md) · [Bảng điều khiển](00-index.md) · [Tài liệu tham khảo →](08-tai-lieu-tham-khao.md)

# CHƯƠNG 5. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

---

> **Nguồn số liệu:**
> - Mô hình chốt `dl-mtl-cafebert-rnn-sal17chunk-h256-s42`: `metrics.json` (dev, 2.422 tin; `best_epoch` 19, `best_epoch_sal` 78), `metrics_test.json` (test, 6.056 tin), `external_37k/metrics.json` (VietJobs-37K).
> - Phương án thay thế và quy tắc hòa: `docs/adr/0001-mo-hinh-chot.md`; `artifacts/dl-mtl-bamibert-rnn-sal17chunk-h256-s42/metrics.json`.
> - Dò tuyến tính: dòng `probe-cafebert-cat-sal17chunk`, `probe-cafebert-sal-sal17chunk` trong `docs/04-results.md`. Mốc không dùng mô hình: `artifacts/eda/floors-sal17-11c.json`.
> - F1 từng lớp của mô hình chốt trên dev: tính từ `predictions_dev.parquet` (`sklearn.metrics.f1_score`, trung bình khớp macro-F1 0,6425). Cỡ lớp train: `artifacts/eda/ch3-v3.json`.
> - Đặc điểm dữ liệu: mục 3.2, 3.3 (`artifacts/eda/ch1-v3.json`, `ch3-v3.json`). Cặp ngành nhầm nhiều nhất: Bảng 4.12.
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
của mô hình hơn là xác nhận nó (mục 5.2).

## 5.2. Hạn chế

Các hạn chế dưới đây đi từ những đặc điểm của dữ liệu đã phân tích ở mục 3.2 và 3.3.
Mỗi hạn chế nêu đặc điểm đó và ảnh hưởng đã đo được lên mô hình.

**Nhóm nghề khác gần như không học được.** Lớp lớn nhất gấp 28,9 lần lớp nhỏ nhất (mục
3.3.1), nhưng với trọng số lớp, cỡ lớp không quyết định lớp nào học kém. Trên dev, hai lớp
nhỏ nhất là nông nghiệp – năng lượng – môi trường và ngôn ngữ – dịch thuật vẫn đạt F1 0,698
và 0,732. Lớp học kém nhất là nhóm nghề khác, F1 chỉ 0,158. Lớp này không có từ đặc trưng
nào trong tiêu đề (mục 3.3.6), tức nó gom các tin không thuộc ngành nào chứ không có nội
dung chung. Chỉ riêng lớp này kéo macro-F1 của mô hình chốt trên dev từ 0,6764 xuống 0,6425
(Bảng 4.10).

**Các ngành lớn gần nhau về nội dung.** Tiêu đề của bốn ngành lớn du lịch, kinh doanh,
sản xuất và logistics đều dẫn đầu bằng từ “nhân viên”, và từ riêng của du lịch – nhà
hàng lại là từ của bán hàng (mục 3.3.6). Lỗi của mô hình dồn đúng vào các cặp này: riêng
cặp du lịch – nhà hàng và kinh doanh – bán hàng có 105 lỗi trên dev, và năm cặp nhầm
nhiều nhất chiếm 32,8 % số lỗi (Bảng 4.12).

**Lương có đuôi dài và một số nhãn có thể sai đơn vị.** 1.948 tin có lương cao bất
thường theo quy tắc IQR; 13 tin trên 200 triệu và 115 tin dưới 2 triệu có thể do nhập sai
đơn vị (mục 3.3.2). Đề tài giữ nguyên các tin này. Sai số lớn tập trung ở một số ít tin:
RMSE tăng từ 7,284 triệu trên dev lên 10,911 triệu trên test, trong khi tỷ lệ tin sai
không quá 20 % gần như giữ nguyên (60,5 % và 60,3 %) (Bảng 4.10).

**Lương phụ thuộc vào các trường phụ.** Ngành chỉ giải thích 3,2 % biến thiên của
log-lương, còn kinh nghiệm yêu cầu giải thích 19,9 % (mục 3.3.3). Kinh nghiệm là một
trong tám trường phụ. Khi tin chỉ có tiêu đề, mô tả và yêu cầu, MAE trên dev tăng từ
3,480 lên 5,046 triệu. Trên VietJobs-37K, bộ chỉ có ba cột này, MAE là 5,994 triệu và R²
trên log1p chỉ còn 0,093 (mục 4.9). Nhãn ngành của bộ này lại qua một bảng quy đổi 60 về
16 nhóm chưa được duyệt.

**Chỉ học trên tin có công bố lương.** Trên tệp gốc (47.707 tin), 71,5 % tin công bố
lương, và tỷ lệ này thay đổi từ 58,6 % đến 76,5 % theo ngành; ngành càng nhỏ càng ít công
bố (mục 3.3.4). Kết quả của đề tài vì vậy chỉ nói về tin có công bố lương, và các ngành
nhỏ mất thêm tin ở bước lọc này.

**Hàm che lương còn sót.** Hàm che bỏ sót số không ghi đơn vị (8.000.000) và số viết tắt
bằng m hoặc k (12m), nên 188 tin (0,62 %) vẫn thấy mức lương của mình (mục 3.2.2). Ảnh
hưởng đo được là nhỏ: bỏ 25 tin như vậy khỏi dev, MAE đổi từ 3,480 thành 3,488 triệu
(mục 4.8.2).

**Tin gần trùng giữa các tập.** Bước làm sạch chỉ bỏ tin trùng khớp hoàn toàn (mục
3.2.1). 280 tin dev (11,6 %) và 710 tin test (11,7 %) vẫn gần trùng một tin train, với độ
tương đồng Jaccard từ 0,9. Nhãn ngành của các cặp này phần lớn khác nhau, nên macro-F1 trên
phần gần trùng chỉ 0,4747, so với 0,6551 trên phần còn lại. Lương của các cặp này phần lớn
bằng nhau, nên MAE trên toàn dev (3,480 triệu) thấp hơn MAE trên phần còn lại (3,703 triệu).

## 5.3. Hướng phát triển

Mỗi hướng dưới đây nhắm vào một hạn chế ở mục 5.2.

1. **Xem lại nhóm nghề khác**: gán các tin của lớp này về ngành gần nhất, hoặc tách khỏi
   bài toán phân loại, vì lớp không có dấu hiệu riêng trong tiêu đề.
2. **Xem lại ranh giới giữa các ngành lớn gần nhau**, bắt đầu từ năm cặp trong Bảng 4.12,
   để các tin cùng nội dung được gán cùng một nhóm.
3. **Kiểm tra các nhãn lương ở hai đầu**, sửa các tin sai đơn vị trước khi huấn luyện, và
   đo lại sai số trên các tin lương cao.
4. **Làm mô hình chịu được tin thiếu trường phụ**, ví dụ huấn luyện cả trên các bản tin
   chỉ giữ tiêu đề, mô tả và yêu cầu, rồi duyệt bảng quy đổi 60 về 16 nhóm và chấm lại
   trên VietJobs-37K.
5. **Mở rộng hàm che lương** cho số không ghi đơn vị và số viết tắt bằng m hoặc k.
6. **Chia dữ liệu theo nhóm tin gần trùng** thay vì chỉ theo tin trùng khớp, để không còn
   cặp tin gần trùng nằm ở hai tập.

---

[← Chương 4](05-chuong-4-thuc-nghiem.md) · [Tài liệu tham khảo →](08-tai-lieu-tham-khao.md)
