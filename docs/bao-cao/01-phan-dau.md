[← Bảng điều khiển](00-index.md) · [Chương 1 →](02-chuong-1-gioi-thieu.md)

# Phần đầu

---

## Trang bìa

<div align="center">

ĐẠI HỌC QUỐC GIA TP. HỒ CHÍ MINH
**TRƯỜNG ĐẠI HỌC CÔNG NGHỆ THÔNG TIN**

**NGUYỄN TRỌNG NGHĨA**

**KHOÁ LUẬN TỐT NGHIỆP**

**XÂY DỰNG HỆ THỐNG PHÂN LOẠI NGÀNH NGHỀ VÀ ƯỚC LƯỢNG MỨC LƯƠNG
TỪ TIN TUYỂN DỤNG TIẾNG VIỆT**

*Building a System for Job Category Classification and Salary Estimation
from Vietnamese Job Postings*

CỬ NHÂN NGÀNH …

TP. HỒ CHÍ MINH, 2026

</div>

> ✍️ **CẦN VIẾT TAY** — điền đúng tên ngành/chuyên ngành và tháng bảo vệ theo mẫu
> bìa chính thức của khoa.

---

## Trang bìa phụ — cán bộ hướng dẫn

<div align="center">

**CÁN BỘ HƯỚNG DẪN**

**TS. LƯU THANH SƠN**

</div>

---

## Lời cảm ơn

> ✍️ **CẦN VIẾT TAY** — đây là phần duy nhất trong quyển báo cáo mang giọng cá
> nhân, không nên để người khác viết hộ. Gợi ý mạch viết, mỗi ý một đoạn ngắn:
>
> 1. Cảm ơn TS. Lưu Thanh Sơn — nói cụ thể một điều thầy đã chỉnh, chứ không nói
>    chung chung. Ví dụ: yêu cầu báo cáo tiến độ hằng tuần đã buộc mỗi quyết định
>    kỹ thuật phải có số đo đi kèm.
> 2. Cảm ơn quý thầy cô Trường Đại học Công nghệ Thông tin.
> 3. Cảm ơn gia đình và bạn bè.
> 4. Một câu nhận trách nhiệm về những thiếu sót còn lại.

---

## Mục lục

> Chèn mục lục tự động trong Word (References → Table of Contents), lấy tới cấp
> Heading 3. Không gõ tay — mục lục gõ tay sẽ sai số trang ngay lần sửa đầu tiên.

Cấu trúc:

```
TÓM TẮT NỘI DUNG KHOÁ LUẬN
CHƯƠNG 1. GIỚI THIỆU ĐỀ TÀI
CHƯƠNG 2. TỔNG QUAN NGHIÊN CỨU
CHƯƠNG 3. PHƯƠNG PHÁP THỰC HIỆN
CHƯƠNG 4. THỰC NGHIỆM VÀ ĐÁNH GIÁ
CHƯƠNG 5. CÀI ĐẶT MÃ NGUỒN THỰC NGHIỆM
CHƯƠNG 6. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN
TÀI LIỆU THAM KHẢO
```

---

## Danh mục hình

> Chèn tự động trong Word (Insert Table of Figures, nhãn `Hình`). Danh sách nguồn
> ảnh nằm ở [00-index.md §6](00-index.md#6-danh-mục-hình-dùng-trong-báo-cáo).

---

## Danh mục bảng

> Chèn tự động trong Word (Insert Table of Figures, nhãn `Bảng`).

---

## Danh mục từ viết tắt

| Viết tắt | Dạng đầy đủ | Nghĩa tiếng Việt |
|---|---|---|
| BPE | Byte-Pair Encoding | Mã hoá cặp byte — cách cắt từ thành đơn vị con |
| CPU | Central Processing Unit | Bộ xử lý trung tâm |
| CUDA | Compute Unified Device Architecture | Nền tảng tính toán trên GPU của NVIDIA |
| EDA | Exploratory Data Analysis | Phân tích khám phá dữ liệu |
| GELU | Gaussian Error Linear Unit | Một hàm kích hoạt phi tuyến |
| GPU | Graphics Processing Unit | Bộ xử lý đồ hoạ |
| IQR | Interquartile Range | Khoảng tứ phân vị |
| MAE | Mean Absolute Error | Sai số tuyệt đối trung bình |
| MPS | Metal Performance Shaders | Nền tảng tăng tốc GPU trên macOS |
| MSE | Mean Squared Error | Sai số bình phương trung bình |
| RMSE | Root Mean Squared Error | Căn bậc hai sai số bình phương trung bình |
| NFC | Normalization Form C | Một dạng chuẩn hoá Unicode |
| NLP | Natural Language Processing | Xử lý ngôn ngữ tự nhiên |
| PhoBERT | — | Mô hình ngôn ngữ tiền huấn luyện cho tiếng Việt |
| R² | Coefficient of Determination | Hệ số xác định |
| VND | Vietnam Dong | Đồng Việt Nam |

---

## Tóm tắt khóa luận

Tin tuyển dụng trực tuyến tại Việt Nam được đăng tự do: nhóm ngành nghề do người đăng tự chọn, và hơn một phần tư số tin không công bố mức lương. Khóa luận xây dựng mô hình học sâu đọc nội dung một tin tuyển dụng tiếng Việt để phân loại nhóm ngành nghề (16 lớp) và ước lượng mức lương (triệu đồng mỗi tháng).

Dữ liệu gồm 48.092 tin thô, còn 47.707 tin sau khi loại trùng khớp hoàn toàn. Sau khi loại 5.220 tin trùng nội dung nhưng khác nhãn ngành và chỉ giữ tin có công bố lương, còn 30.279 tin, chia thành ba tập train / dev / test gồm 21.801 / 2.422 / 6.056 tin. Mọi con số lương trong văn bản được che trước khi đưa vào mô hình để tránh rò rỉ nhãn.

Tin tuyển dụng được biểu diễn bằng vectơ của các bộ mã hóa tiền huấn luyện được giữ đóng băng. Giai đoạn 1 so sánh đầu Dense trên năm bộ mã hóa PhoBERT, CafeBERT, ViSoBERT, XLM-R và BamiBERT. Giai đoạn 2 dùng đầu RNN (hai nhánh BiGRU và BiLSTM, mỗi nhánh có một lớp tích chập) và mô hình đa nhiệm dùng chung phần thân cho hai bài toán. Mọi lựa chọn dựa trên tập dev, có đối chiếu với mốc không dùng mô hình và với dò tuyến tính trên cùng vectơ.

Mô hình chốt là mô hình đa nhiệm gồm bộ mã hóa CafeBERT và phần thân RNN. Trên tập dev, mô hình đạt macro-F1 0,6425 và MAE 3,480 triệu, thấp hơn 37,7 % so với mốc đoán trung vị (5,586 triệu). Trên tập test, hai con số này là 0,6262 và 3,847 triệu. Trên bộ dữ liệu ngoài VietJobs-37K, mô hình đạt macro-F1 0,6291 (2.814 tin) và MAE 5,994 triệu (6.114 tin). Nhãn ngành chỉ giải thích 3,2 % biến thiên của log-lương, nên mô hình lương phải đọc tín hiệu từ chính văn bản.

Từ khóa: xử lý ngôn ngữ tự nhiên tiếng Việt, phân loại văn bản, ước lượng mức lương,
học đa nhiệm, CafeBERT, PhoBERT, tin tuyển dụng.

> **Nguồn số liệu:** `artifacts/eda/summary.json` (48.092, 47.707) ·
> `data/processed/splits-sal17-11c` (30.279; 21.801 / 2.422 / 6.056) · `artifacts/eda/eda-v3.json` (3,2 %) ·
> `artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/metrics.json` và Chương 4 (Bảng 4.10, 4.11, mục 4.9).

---

[← Bảng điều khiển](00-index.md) · [Chương 1 →](02-chuong-1-gioi-thieu.md)
