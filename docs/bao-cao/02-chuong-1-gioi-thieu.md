[← Phần đầu](01-phan-dau.md) · [Bảng điều khiển](00-index.md) · [Chương 2 →](03-chuong-2-tong-quan.md)

# CHƯƠNG 1. TỔNG QUAN

---

## 1.1. Bối cảnh thị trường tuyển dụng trực tuyến ở Việt Nam

Thị trường tuyển dụng trực tuyến tại Việt Nam vận hành theo cơ chế đăng tin gần như
tự do. Nhà tuyển dụng tự nhập tiêu đề, tự viết mô tả công việc và yêu cầu ứng viên.
Họ cũng tự chọn ngành nghề trong một danh sách thả xuống, và tự quyết định có ghi
mức lương hay không.

Với người tìm việc, hai thông tin quan trọng nhất của một tin tuyển dụng là công việc
thuộc ngành nào và được trả bao nhiêu. Cả hai thông tin này đều do người đăng tin tự
khai, không qua kiểm tra. Vì vậy, khi dữ liệu tuyển dụng được thu thập ở quy mô lớn,
chất lượng của chính hai trường này trở thành vấn đề.

## 1.2. Vấn đề nhãn ngành nghề nhiễu và tin không công bố lương

Thứ nhất, nhãn ngành nghề không nhất quán. Trong 30.279 tin của dữ liệu v3, có 75 tin
có tiêu đề chứa cụm "kinh doanh bất động sản". Trong số này, 33 tin được gán vào nhóm
kinh doanh, bán hàng, chăm sóc khách hàng; 29 tin vào nhóm xây dựng, kiến trúc, bất
động sản; 8 tin vào nhóm tài chính; và 5 tin vào nhóm marketing. Một cụm từ chỉ cùng
một loại công việc nhưng xuất hiện ở bốn nhóm nhãn. Tương tự, trong 5 tin có tiêu đề
chứa cụm "quản trị website", 3 tin được gán vào nhóm nghề khác và 2 tin vào nhóm
marketing. Mô hình học từ dữ liệu này vì vậy có thể học cả sự không nhất quán trong
cách gán nhãn.

Thứ hai, nhiều tin không nêu mức lương. Trên tệp gốc gồm 47.707 tin sau khi loại trùng,
71,5 % tin có công bố lương; 28,5 % còn lại không có thông tin lương.

Thứ ba, tỷ lệ công bố lương khác nhau giữa các ngành. Trên cùng tệp gốc, tỷ lệ này nằm
trong khoảng 58,6–76,5 %. Tỷ lệ công bố lương có tương quan dương với quy mô ngành
(Pearson giữa tỷ lệ công bố và logarit số tin: 0,610). Điều này cho thấy các ngành ít tin
thường có ít nhãn lương hơn. Chúng đồng thời có ít mẫu để mô hình học phân loại.

Tự động phân loại ngành nghề và ước lượng mức lương từ chính nội dung văn bản của tin
đăng vì vậy có ý nghĩa thực tiễn. Nó trả lại cho người tìm việc một điểm tham chiếu mà
thị trường không tự cung cấp.

> **Nguồn số liệu:** Đếm lại tiêu đề trên `splits-sal17-11c/{train,dev,test}.csv` sau khi ghép ba tập (30.279 tin; chuẩn hóa NFC và không phân biệt hoa thường); kết quả khớp `artifacts/eda/ch1-v3.json` (`title_examples`) ·
> `artifacts/eda/summary.json` (`disclosure_rate` = 0,7146;
> `per_category[*].disclosure_rate` từ 0,5855 đến 0,7649;
> `distribution.size_vs_disclosure_pearson_logn` = 0,6097).

## 1.3. Phát biểu bài toán

Đề tài giải quyết hai bài toán trên cùng một đầu vào là văn bản của một tin tuyển dụng
tiếng Việt: phân loại đơn nhãn vào 16 nhóm ngành và ước lượng mức lương bằng hồi quy.
Thí nghiệm bắt đầu bằng các mô hình đơn nhiệm, sau đó huấn luyện chung hai bài toán
trong một mô hình đa nhiệm. Tập nghiên cứu chỉ gồm tin có công bố lương; vì vậy đề tài
không dự đoán việc tin có công bố lương hay không.

### 1.3.1. Đầu vào

Một tin tuyển dụng gồm ba trường văn bản chính:

- tiêu đề tin (`job_title`), tín hiệu ngành nghề mạnh nhất;
- mô tả công việc (`description`), nguồn thông tin về cấp bậc và quy mô;
- yêu cầu ứng viên (`requirements_text`), chứa kinh nghiệm, bằng cấp, ngoại ngữ.

Tám trường phụ được ghép vào sau phần yêu cầu: địa điểm, bằng cấp, kỹ năng, ngôn ngữ,
kinh nghiệm, giờ làm, hình thức làm việc và phúc lợi. Tổng cộng mô hình đọc 11 cột.

Mọi con số lương xuất hiện trong văn bản được che đi trước khi đưa vào mô hình lương,
để mô hình không đọc được đáp án ngay trong đầu vào.

### 1.3.2. Đầu ra

Bài toán phân loại trả về một trong 16 nhóm ngành, đánh giá chính bằng macro-F1. Bài
toán ước lượng lương trả về một số thực, đơn vị triệu đồng mỗi tháng, đánh giá chính
bằng MAE. Mô hình học trên `log1p` của mức lương giữa khoảng.

### 1.3.3. Ví dụ minh họa

Đầu vào (tin dựng để minh họa): tiêu đề "Nhân Viên Kinh Doanh Bất Động Sản"; mô tả
"Tìm kiếm khách hàng tiềm năng, tư vấn sản phẩm căn hộ..."; yêu cầu "Tốt nghiệp Cao
đẳng trở lên, có 2 năm kinh nghiệm...".

Đầu ra: một nhóm ngành và một mức lương ước lượng tính bằng triệu đồng mỗi tháng.

Ví dụ này cho thấy bài toán không tầm thường. Ngay trong dữ liệu, các tin có tiêu đề
này chia gần đều giữa nhãn kinh doanh và nhãn xây dựng – bất động sản (§1.2). Còn
"2 năm kinh nghiệm" là một tín hiệu lương nằm trong văn bản, không nằm trong nhãn
ngành.

## 1.4. Những thách thức của đề tài

- **Dữ liệu lệch lớp mạnh.** Trong dữ liệu v3, lớp lớn nhất có 5.286 tin, gấp 28,9 lần
  lớp nhỏ nhất (183 tin). Một mô hình chỉ học các
  lớp lớn vẫn có độ chính xác cao nhưng bỏ rơi phần đuôi.
- **Nhãn nhiễu và các ngành chồng lấn.** Nhãn do người đăng tự chọn. Trong train v3,
  nhiều nhóm có cùng văn bản nhưng khác nhãn; năm cặp ngành có nhiều nhóm xung đột nhất
  được phân tích ở Chương 3.
- **Lương lệch và nhãn gần đúng.** Dữ liệu v3 chỉ giữ tin có công bố lương; 93,0 %
  trong số này nêu một khoảng lương. Độ lệch lương thô là 12,15.
- **Ngành nghề gần như không nói gì về lương.** Nhãn ngành chỉ giải thích 3,2 % biến
  thiên của log-lương. Mô hình lương vì vậy phải đọc tín hiệu từ chính văn bản.
- **Tin dài.** Sau khi ghép 11 cột, văn bản vượt giới hạn đầu vào của nhiều bộ mã hóa;
  vì vậy đề tài so sánh cắt bỏ với chia đoạn ở Chương 4.

> **Nguồn số liệu:** `artifacts/eda/ch1-v3.json` (`class_counts`, `imbalance_ratio` =
> 28,885, `salary_skew_raw` = 12,150, `salary_is_range_share` = 0,930,
> `eta2_category_logsalary` = 0,032; phạm vi: train + dev + test của v3) ·
> `artifacts/eda/t24-conflict-groups.json` (các cặp nhãn xung đột trên train v3).

## 1.5. Mục tiêu của đề tài

**Mục tiêu tổng quát:** xây dựng mô hình học sâu phân loại ngành nghề và ước lượng
mức lương từ nội dung tin tuyển dụng tiếng Việt.

**Mục tiêu cụ thể:**

1. Biểu diễn tin tuyển dụng bằng vectơ ngữ cảnh từ các mô hình ngôn ngữ tiền huấn
   luyện cho tiếng Việt.
2. Thử lần lượt đầu mạng Dense, đầu mạng RNN và mô hình đa nhiệm trên các bộ mã hóa
   khác nhau, để chọn ra cấu hình tốt nhất trên tập dev.
3. Đối chiếu các mô hình với mốc cơ sở không dùng mô hình và đầu dò tuyến tính trên
   cùng vectơ CafeBERT.
4. Chọn mô hình bằng tập dev và báo cáo kết quả của mô hình chốt.

## 1.6. Đối tượng và phạm vi nghiên cứu

**Đối tượng nghiên cứu** là nội dung văn bản của tin tuyển dụng tiếng Việt, và mối
liên hệ giữa nội dung đó với ngành nghề và mức lương của vị trí.

**Phạm vi dữ liệu:** VietJobs có 48.092 tin thô, còn 47.707 tin sau khi loại trùng
khớp hoàn toàn. Sau khi loại các tin trùng 17 cột không phải nhãn nhưng xung đột nhãn
ngành và chỉ giữ tin có công bố lương, dữ liệu v3 còn 30.279 tin thuộc 16 nhóm ngành.
Chia theo nhóm với tỷ lệ train:test = 8:2, rồi train:dev = 9:1, thu được 21.801 / 2.422 /
6.056 tin. Đơn vị lương là triệu đồng mỗi tháng.

**Phạm vi mô hình:** các bộ mã hóa được giữ đóng băng trọng số; phần đầu mạng được
huấn luyện. Mô hình đọc 11 cột văn bản như mô tả ở §1.3.1.

> **Nguồn số liệu:** `data/processed/manifest.json` (`source_rows` = 48.092,
> `rows_after_exact_dedup` = 47.707) ·
> `data/processed/splits-sal17-11c/build_meta.json` (quy tắc dựng v3) ·
> `artifacts/eda/ch3-v3.json` (`rows` = 21.801 / 2.422 / 6.056) ·
> `artifacts/eda/ch1-v3.json` (`n_rows` = 30.279).

## 1.7. Phương pháp nghiên cứu

Đề tài thực nghiệm qua hai giai đoạn. Giai đoạn 1 so sánh đầu Dense trên vectơ của năm
bộ mã hóa, đồng thời đánh giá cắt bỏ và chia đoạn cho tin dài. Giai đoạn 2 thay Dense
bằng đầu RNN hai nhánh BiGRU và BiLSTM, rồi huấn luyện chung phân loại ngành và ước
lượng lương trong mô hình đa nhiệm. Các lựa chọn được thực hiện trên dev và đối chiếu
với mốc không dùng mô hình cùng đầu dò tuyến tính trên vectơ CafeBERT.

## 1.8. Những đóng góp của đề tài

1. **Mô hình chốt cho hai bài toán.** Mô hình đa nhiệm CafeBERT + RNN đạt macro-F1
   0,6425 và MAE 3,480 triệu trên dev, cao nhất trong năm mô hình đa nhiệm cùng cấu
   hình. Các mô hình đơn nhiệm tốt nhất đạt điểm gần bằng (phân loại macro-F1 0,6406;
   lương MAE 3,540 triệu), nhưng phải dùng hai mô hình mới làm được hai bài toán. Đề
   tài coi chênh lệch macro-F1 dưới 0,008 là ngang nhau, nên chọn một mô hình đa nhiệm
   cho gọn. BamiBERT có điểm sát nhất với mô hình chốt (0,6420; MAE 3,510 triệu), nên
   được ghi là phương án thay thế. Trên test, mô hình chốt đạt macro-F1 0,6262
   và MAE 3,847 triệu. Điểm test này được ghi nhận là test-informed; việc chọn mô hình
   vẫn dựa trên dev.
2. **So sánh năm bộ mã hóa và các đầu mạng** trên cùng dữ liệu v3; CafeBERT dẫn đầu
   trong các mô hình Dense và RNN đã so sánh.
3. **Đo đặc điểm ảnh hưởng tới thiết kế:** lệch lớp 28,9:1, độ lệch lương 12,15 và
   tỷ lệ ngành giải thích log-lương 3,2 %.

> **Nguồn số liệu:** `artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/metrics.json`
> (`metrics_cat.f1_macro` = 0,6425, `metrics_sal.mae_trieu` = 3,4804; dev, n = 2.422) ·
> `artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/metrics_test.json` (test, n = 6.056) ·
> `artifacts/dl-mtl-bamibert-rnn-sal17chunk-h256-s42/metrics.json` (0,6420; MAE 3,510) ·
> `artifacts/dl-mtl-cafebert-rnn-sal17chunk-s42/metrics.json` (0,6406; MAE 3,540) ·
> `artifacts/eda/ch1-v3.json` (các phép đo mô tả v3).

## 1.9. Cấu trúc khóa luận

Khóa luận gồm năm chương, theo mục lục hiện tại.

- **Chương 1 – Tổng quan:** bối cảnh, vấn đề, bài toán, thách thức, mục tiêu, phạm vi,
  phương pháp và đóng góp.
- **Chương 2 – Cơ sở lý thuyết:** mô tả bài toán, các công trình liên quan, các mô
  hình ngôn ngữ tiền huấn luyện, các kiến trúc đầu mạng, học đa nhiệm và hàm mất mát.
- **Chương 3 – Bộ dữ liệu VietJobs:** kiểm toán, làm sạch, chống rò rỉ, phân chia và
  phân tích khám phá dữ liệu.
- **Chương 4 – Cài đặt thử nghiệm và kết quả:** độ đo, thiết lập, các giai đoạn so sánh,
  mô hình chốt và phân tích lỗi.
- **Chương 5 – Kết luận và hướng phát triển.**

---

[← Phần đầu](01-phan-dau.md) · [Chương 2 →](03-chuong-2-tong-quan.md)
