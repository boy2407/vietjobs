# Nháp Chương 3 — Dữ liệu và hệ thống đề xuất (T29)

Bản nháp để dán vào Doc `18Dee72O…`, thay nội dung Chương 3 hiện có và thêm mục 3.4.
Chỉ dữ liệu v3 (`VIETJOBS_SPLITS=splits-sal17-11c`). Các dòng `⛔` là việc báo tác giả,
không chép vào Doc (quy-uoc-viet.md §1).

Quyết định của tác giả trong phiên 2026-12-04: thêm 3.4 theo T25; mục 3.3 đo trên v3
(30.279 tin); 3.3.4 đo độ dài theo năm bộ mã hóa; 3.2.2 nói bốn cách xử lý nhãn nhiễu;
đếm theo dòng, không dùng số nhóm của tệp gốc (34.899).

> **Nguồn số liệu:**
> - Tệp gốc: `data/processed/splits-sal17-11c/manifest.json` (48.092 tin, 18 cột, sha256, 47.707 sau xóa trùng khớp, 385 tin bị xóa).
> - Các bước lọc v3 và số chia: `data/processed/splits-sal17/build_meta.json` (5.220; 30.279; 21.801 / 2.422 / 6.056; 15.201 / 2.414 / 5.963 nhóm). 42.487 và 12.208 là phép trừ.
> - Độ điền trường phụ, lương v3, chia tập: `artifacts/eda/ch3-v3.json`.
> - Cỡ lớp, độ lệch lương, eta² trên v3: `artifacts/eda/ch1-v3.json`. 55,5 % và 4,0 % cộng từ `class_counts` của file này.
> - Mốc đoán lớp lớn nhất: `artifacts/eda/floors-sal17-11c.json`.
> - Tỷ lệ công bố lương (trước bước lọc), 10,65 %: `artifacts/eda/summary.json` (tệp gốc 47.707).
> - Nhóm tin mâu thuẫn trong train: `artifacts/eda/t24-conflict-groups.json` (tạo lại 2026-12-04); năm cặp lớp: `artifacts/eda/t24-pairs.json` (`scripts/t24_pairs.py`, chạy lại 2026-12-04).
> - Độ dài token năm bộ mã hóa: `artifacts/eda/token_lengths-sal17-11c-5enc.json` (đo 2026-12-04).
> - Kiến trúc và siêu tham số: `artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/config.json`, `metrics.json`; `src/vietjobs/dl/heads.py` (`BiGruLstmCnn`, `MultiTaskRnn`), `train_mtl.py`, `encode.py` (`_pieces`, `RaggedTokens`), `train_dl.py` (`compute_salary_bin_weights`).
> - Kiểm tra 0 tin còn con số kèm đồng/USD sau khi che: nhật ký `tasks/T23-split-sal17.md` (2026-11-24).

---

## 3. DỮ LIỆU VÀ HỆ THỐNG ĐỀ XUẤT

Chương này mô tả dữ liệu đi qua những bước nào trước khi vào mô hình (3.1, 3.2), dữ liệu
sau xử lý trông ra sao (3.3), và hệ thống đề tài dựng trên dữ liệu đó (3.4).

### 3.1. Nguồn dữ liệu và kiểm toán dữ liệu

Bộ dữ liệu của đề tài là bộ VietJobs do Phạm Dinh, Nguyễn Huy và El-Haj công bố [13],
dưới dạng tệp VietJobs.csv gồm 48.092 tin tuyển dụng tiếng Việt và 18 cột, đơn vị lương
là triệu đồng mỗi tháng. Mã băm sha256 của tệp được ghi vào tệp manifest.json. Nếu tệp
thô thay đổi, mọi con số đã đo mất tính so sánh, và mã băm cho phát hiện điều đó ngay.

Bảng 3.1: Các nhóm trường dữ liệu

| Nhóm | Các cột | Vai trò |
|---|---|---|
| Văn bản tự do | job_title, description, requirements_text | Đầu vào của mô hình |
| Danh sách | qualifications, technical_skills, soft_skills, benefits | Đầu vào, trừ soft_skills |
| Có cấu trúc | location, country, languages_required, experience_required, contract_type, working_hours | Đầu vào, trừ country |
| Nhãn | category, salary, salary_min, salary_max, salary_avg | Đáp án, không bao giờ là đầu vào |

Toàn bộ các cột được đọc dưới dạng chuỗi, chỉ chuỗi rỗng mới được coi là giá trị khuyết.
Để thư viện tự suy kiểu sẽ âm thầm biến "01" thành 1, hoặc biến "NA" thành giá trị khuyết.

Mô hình đọc 11 cột: ba trường văn bản chính là tiêu đề, mô tả và yêu cầu, cùng tám
trường phụ là địa điểm, bằng cấp, kỹ năng kỹ thuật, ngôn ngữ, kinh nghiệm, giờ làm, hình
thức hợp đồng và phúc lợi. Tám trường phụ được viết thành chữ có nhãn và nối vào cuối
trường yêu cầu (mục 3.2.4). Trên dữ liệu v3 (30.279 tin), địa điểm, kinh nghiệm và hình
thức hợp đồng được điền ở mọi tin, bằng cấp ở 99,09 %, giờ làm ở 90,99 %, kỹ năng kỹ
thuật ở 86,6 % và ngôn ngữ ở 21,44 %. Trường trống được bỏ qua khi nối.

### 3.2. Tiền xử lý dữ liệu

Từ tệp gốc đến bộ dữ liệu v3 mà mọi mô hình ở Chương 4 dùng, dữ liệu đi qua năm bước
(Bảng 3.2). Ba bước đầu bỏ dòng, hai bước sau không bỏ dòng nào.

Bảng 3.2: Các bước từ tệp gốc đến bộ dữ liệu v3

| Bước | Việc làm | Số tin còn lại | Mục |
|---|---|---|---|
| 1 | Xóa dòng giống nhau trên cả 18 cột | 48.092 → 47.707 | 3.2.1 |
| 2 | Bỏ dòng giống nhau trên 17 cột nhưng khác nhãn ngành | 47.707 → 42.487 | 3.2.2 |
| 3 | Chỉ giữ tin có công bố lương | 42.487 → 30.279 | 3.2.2 |
| 4 | Che số lương, xử lý tiếng Việt, ghép 11 cột | 30.279 | 3.2.3, 3.2.4 |
| 5 | Chia train, dev, test | 21.801 / 2.422 / 6.056 | 3.2.5 |

#### 3.2.1. Loại trùng lặp và sửa nhãn lương

Hai dòng giống nhau trên cả 18 cột không thêm thông tin, chúng là lỗi nhập liệu. Để lại,
cùng một tin có thể rơi vào cả train và test, và điểm trên test không còn đo khả năng
tổng quát. Bước 1 xóa 385 dòng như vậy, còn 47.707 dòng.

Nhãn lương được sửa bằng bốn phép, mỗi phép ứng với một dạng lỗi có thật trong dữ liệu.

Bảng 3.3: Bốn phép sửa nhãn lương

| Hiện tượng | Cách sửa |
|---|---|
| salary_min > salary_max | Hoán đổi hai biên |
| Chỉ công bố một biên | Dùng biên có thật cho cả hai |
| Không công bố con số nào | salary_disclosed = 0, không dùng làm nhãn lương |
| Phân bố lệch phải nặng | Nhãn hồi quy là log1p(salary_mid) |

Phần đuôi phải được giữ lại. Trên 30.279 tin v3, 1.948 tin nằm trên hàng rào IQR 28
triệu. Ở hai biên có 13 tin trên 200 triệu và 115 tin dưới 2 triệu, nghi nhập sai đơn
vị; các tin này không bị sửa. Cái đuôi được xử lý bằng phép biến đổi log1p trên nhãn
(mục 3.3.2).

#### 3.2.2. Lọc cho lược đồ v3

Bước 2 bỏ các tin xung đột nhãn: những tin giống hệt một tin khác trên cả 17 cột không
phải nhãn nhưng mang nhãn ngành khác. Cùng một nội dung với hai đáp án là nhiễu chắc
chắn, mô hình không thể học đúng cả hai. Cả nhóm bị bỏ, không giữ bản nào, vì không có
căn cứ để biết nhãn nào đúng. Bước này bỏ 5.220 tin, còn 42.487 tin.

Bước 3 chỉ giữ tin có công bố lương. Tin không công bố không có nhãn cho bài toán lương
(mục 3.3.3). Giữ chung một tập tin cho cả hai bài toán thì hai bài toán học và được chấm
trên đúng cùng dữ liệu, và mô hình đa nhiệm (mục 2.2.3) không phải bỏ trống nhãn lương ở
một phần dữ liệu. Bước này bỏ 12.208 tin, còn 30.279 tin, cả 16 nhóm ngành đều có mặt.

Bước 2 chỉ bỏ những tin trùng trên toàn bộ 17 cột, nên nhãn mâu thuẫn ở mức lỏng hơn vẫn
còn. Trong train, 3.665 nhóm tin có cùng tiêu đề, mô tả và yêu cầu nhưng mang nhiều nhãn,
gồm 8.316 tin.

Đề tài đặt một quy tắc cho các xung đột còn lại: không gán lại nhãn. Mọi nhãn được giữ
như người đăng tin đã chọn, để mọi cải thiện đến từ mô hình chứ không từ việc sửa dữ
liệu. Vì vậy các tin chỉ trùng ba trường chính mà khác nhãn vẫn nằm trong tập huấn luyện.

Các xung đột tập trung ở một số cặp lớp. Bảng 3.4 liệt kê năm cặp có nhiều nhóm tin mâu
thuẫn nhất trong train.

Bảng 3.4: Năm cặp lớp có nhiều nhóm tin mâu thuẫn nhất trong train

| Lớp A | Lớp B | Nhóm tin trong train mang cả hai nhãn |
|---|---|---|
| Du lịch – nhà hàng | Kinh doanh – bán hàng | 414 |
| Du lịch – nhà hàng | Sản xuất – lao động phổ thông | 304 |
| Marketing – truyền thông | Thiết kế – nghệ thuật | 294 |
| Kinh doanh – bán hàng | Sản xuất – lao động phổ thông | 281 |
| Kinh doanh – bán hàng | Marketing – truyền thông | 251 |

Đề tài thử bốn cách xử lý các xung đột còn lại mà không sửa nhãn (mục 2.4). Kết quả và
lý do không chọn được trình bày ở mục 4.6.

