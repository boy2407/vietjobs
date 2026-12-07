[← Chương 2](03-chuong-2-tong-quan.md) · [Bảng điều khiển](00-index.md) · [Chương 4 →](05-chuong-4-thuc-nghiem.md)

# CHƯƠNG 3. DỮ LIỆU VÀ HỆ THỐNG ĐỀ XUẤT

---

> **Nguồn số liệu:**
> - Tệp gốc: `data/processed/splits-sal17-11c/manifest.json` (48.092 tin, 18 cột, sha256, 47.707 sau xóa trùng khớp, 385 tin bị xóa).
> - Các bước lọc v3 và số chia: `data/processed/splits-sal17/build_meta.json` (5.220; 30.279; 21.801 / 2.422 / 6.056). 42.487 và 12.208 là phép trừ.
> - Độ điền trường phụ, lương v3, chia tập (χ², PSI, tin đăng lại, Bảng 3.6): `artifacts/eda/ch3-v3.json`.
> - Cỡ lớp, độ lệch lương, eta² trên v3: `artifacts/eda/ch1-v3.json`. 55,5 % và 4,0 % cộng từ `class_counts` của file này.
> - Mốc đoán lớp lớn nhất: `artifacts/eda/floors-sal17-11c.json`.
> - Tỷ lệ công bố lương (trước bước lọc), 10,65 %: `artifacts/eda/summary.json` (tệp gốc 47.707).
> - Nhóm tin mâu thuẫn trong train: `artifacts/eda/t24-conflict-groups.json`; năm cặp lớp (Bảng 3.3): `artifacts/eda/t24-pairs.json`.
> - Độ dài token năm bộ mã hóa (Bảng 3.8): `artifacts/eda/token_lengths-sal17-11c-5enc.json`.
> - Kiến trúc và siêu tham số (mục 3.4): `artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/config.json`, `metrics.json`; `src/vietjobs/dl/heads.py`, `train_mtl.py`, `encode.py`, `train_dl.py`.
> - Kiểm tra 0 tin còn con số kèm đồng/USD sau khi che: nhật ký `tasks/T23-split-sal17.md` (2026-11-24).
> - Lỗ hổng che lương (188 tin, 127/25/36): `artifacts/eda/mask-leak-v3.json`; MAE dev có và không có tin lộ: `artifacts/eda/mask-leak-impact-dev.json`; ext37k 1/6.161: `artifacts/eda/mask-leak-ext37k.json`.
> - Phân tích mục 3.3 (phân bố lương, lương theo ngành và kinh nghiệm, từ đặc trưng của tiêu đề, Hình 3.1–3.5, Bảng 3.7, 3.9): `artifacts/eda/eda-v3.json` (`scripts/eda_v3.py`, chạy 2026-12-07).
> - Bản thảo trên Google Doc là bản gốc; tệp này chép lại Chương 3 của Doc (đối chiếu 2026-12-07, T37 và T27). Bảng nguồn chi tiết: `tasks/T29-nhap-chuong-3.md`.

Chương này mô tả dữ liệu đi qua những bước nào trước khi vào mô hình (3.1, 3.2), dữ liệu sau xử lý trông ra sao (3.3), và hệ thống đề tài dựng trên dữ liệu đó (3.4).

## 3.1. Nguồn dữ liệu và kiểm toán dữ liệu

Bộ dữ liệu của đề tài là bộ VietJobs do Phạm Dinh, Nguyễn Huy và El-Haj công bố [13], dưới dạng tệp `VietJobs.csv` gồm 48.092 tin tuyển dụng tiếng Việt và 18 cột, đơn vị lương là triệu đồng mỗi tháng. Mã băm sha256 của tệp được ghi vào tệp manifest.json. Nếu tệp thô thay đổi, mọi con số đã đo mất tính so sánh, và mã băm cho phát hiện điều đó ngay.

**Bảng 3.1: Các nhóm trường dữ liệu**

| Nhóm | Cột | Vai trò |
|---|---|---|
| Văn bản | tiêu đề, mô tả, yêu cầu | Đầu vào (3 cột) |
| Trường phụ | địa điểm, bằng cấp, kỹ năng kỹ thuật, ngôn ngữ, kinh nghiệm, giờ làm, hợp đồng, phúc lợi | Đầu vào (8 cột), nối sau yêu cầu |
| Không dùng | soft_skills, country | Bỏ |
| Nhãn | category, salary_mid (trung điểm của salary_min và salary_max) | Đáp án |

Toàn bộ các cột được đọc dưới dạng chuỗi, chỉ chuỗi rỗng mới được coi là giá trị khuyết. Để thư viện tự suy kiểu sẽ âm thầm biến “01” thành 1, hoặc biến “NA” thành giá trị khuyết.

Mô hình đọc 11 cột đầu vào (Bảng 3.1), ghép thành một chuỗi theo mục 3.2.2. Trên dữ liệu đã làm sạch (30.279 tin, mục 3.2), địa điểm, kinh nghiệm và hình thức hợp đồng được điền ở mọi tin, bằng cấp ở 99,09 %, giờ làm ở 90,99 %, kỹ năng kỹ thuật ở 86,6 % và ngôn ngữ ở 21,44 %. Trường trống được bỏ qua khi nối.

## 3.2. Tiền xử lý dữ liệu

Từ tệp gốc 48.092 tin, dữ liệu được làm sạch còn 30.279 tin, từ đây gọi là bộ dữ liệu đã làm sạch. Sau đó văn bản của mỗi tin được đưa về dạng mà bộ mã hóa đọc, và bộ dữ liệu được chia thành ba tập. Mọi mô hình ở Chương 4 dùng bộ dữ liệu này.

### 3.2.1. Làm sạch dòng và nhãn

Ba bước bỏ dòng chạy theo thứ tự dưới đây; nhãn lương được sửa xen giữa, không bỏ dòng nào.

Bước đầu tiên xóa các dòng giống nhau trên cả 18 cột. Hai dòng như vậy không thêm thông tin, chúng là lỗi nhập liệu. Để lại, cùng một tin có thể rơi vào cả train và test, và điểm trên test không còn đo khả năng tổng quát. Bước này xóa 385 dòng, còn 47.707 dòng.

Nhãn lương được sửa bằng ba phép, mỗi phép ứng với một dạng lỗi có thật trong dữ liệu (Bảng 3.2).

**Bảng 3.2: Ba phép sửa nhãn lương**

| Hiện tượng | Cách sửa |
|---|---|
| salary_min > salary_max | Hoán đổi hai biên |
| Chỉ công bố một biên | Dùng biên có thật cho cả hai |
| Không công bố con số nào | salary_disclosed = 0, không dùng làm nhãn lương |

Phần đuôi phải được giữ lại. Trên 30.279 tin, 1.948 tin nằm trên hàng rào IQR 28 triệu. Ở hai biên có 13 tin trên 200 triệu và 115 tin dưới 2 triệu, nghi nhập sai đơn vị; các tin này không bị sửa. Cái đuôi được xử lý trong hàm mất mát (mục 2.3.2).

Bước thứ hai bỏ các tin xung đột nhãn: những tin giống hệt một tin khác trên cả 17 cột không phải nhãn nhưng mang nhãn ngành khác. Cùng một nội dung với hai đáp án là nhiễu chắc chắn, mô hình không thể học đúng cả hai. Cả nhóm bị bỏ, không giữ bản nào, vì không có căn cứ để biết nhãn nào đúng. Bước này bỏ 5.220 tin, còn 42.487 tin.

Bước này chỉ bỏ những tin trùng trên toàn bộ 17 cột, nên nhãn mâu thuẫn ở mức lỏng hơn vẫn còn. Trong train, 3.665 nhóm tin có cùng tiêu đề, mô tả và yêu cầu nhưng mang nhiều nhãn, gồm 8.316 tin.

Đề tài đặt một quy tắc cho các xung đột còn lại: không gán lại nhãn. Mọi nhãn được giữ như người đăng tin đã chọn, để mọi cải thiện đến từ mô hình chứ không từ việc sửa dữ liệu. Vì vậy các tin chỉ trùng ba trường chính mà khác nhãn vẫn nằm trong tập huấn luyện.

Các xung đột tập trung ở một số cặp lớp. Bảng 3.3 liệt kê năm cặp có nhiều nhóm tin mâu thuẫn nhất trong train.

**Bảng 3.3: Năm cặp lớp có nhiều nhóm tin mâu thuẫn nhất trong train**

| Lớp A | Lớp B | Nhóm tin trong train mang cả hai nhãn |
|---|---|---|
| Du lịch – nhà hàng | Kinh doanh – bán hàng | 414 |
| Du lịch – nhà hàng | Sản xuất – lao động phổ thông | 304 |
| Marketing – truyền thông | Thiết kế – nghệ thuật | 294 |
| Kinh doanh – bán hàng | Sản xuất – lao động phổ thông | 281 |
| Kinh doanh – bán hàng | Marketing – truyền thông | 251 |

Đề tài thử bốn cách xử lý các xung đột còn lại mà không sửa nhãn (mục 2.3.1). Kết quả và lý do không chọn được trình bày ở mục 4.6.

Bước thứ ba chỉ giữ tin có công bố lương. Tin không công bố không có nhãn cho bài toán lương (mục 3.3.4). Giữ chung một tập tin cho cả hai bài toán thì hai bài toán học và được chấm trên đúng cùng dữ liệu, và mô hình đa nhiệm (mục 2.2.3) không phải bỏ trống nhãn lương ở một phần dữ liệu. Bước này bỏ 12.208 tin, còn 30.279 tin, cả 16 nhóm ngành đều có mặt.

### 3.2.2. Chuẩn bị văn bản đầu vào

Các bộ mã hóa tách văn bản thành đơn vị con rồi tra trong bảng nhúng đã học từ kho văn bản đã chuẩn hóa. Văn bản lệch khỏi dạng đó không gây lỗi, nó chỉ vỡ thành những mảnh hiếm và cho vectơ kém hơn. Các bước ở Bảng 3.4 đưa văn bản về đúng dạng mà bộ mã hóa đã học, theo đúng thứ tự trong bảng. Không bước nào bỏ dòng.

**Bảng 3.4: Các bước xử lý văn bản trước khi vào bộ mã hóa**

|  | Bước | Ví dụ | Áp dụng cho |
|---|---|---|---|
| 1 | Chuẩn hóa Unicode NFC, bỏ ký tự điều khiển, gộp khoảng trắng | e + hai dấu tổ hợp → ế | Mọi bộ mã hóa |
| 2 | Chuẩn hóa vị trí dấu thanh | hòa = hoà; thúy = thuý | Mọi bộ mã hóa |
| 3 | Mở rộng từ viết tắt | NV → nhân viên; BHXH → bảo hiểm xã hội | Mọi bộ mã hóa |
| 4 | Che con số lương | 18 triệu → `<SALARY>` | Mọi bộ mã hóa, cả hai bài toán |
| 5 | Tách từ (underthesea) | nhân viên → nhân_viên | Chỉ PhoBERT |
| 6 | Ghép 11 cột: tiêu đề . mô tả . yêu cầu, rồi tám trường phụ có nhãn, phúc lợi đứng cuối | … yêu cầu . Địa điểm: … . Phúc lợi: … | Mọi bộ mã hóa |
| 7 | Tách đơn vị con, chia đoạn theo độ dài tối đa | — | 256 token (PhoBERT), 512 (CafeBERT, XLM-R, ViSoBERT), 1024 (BamiBERT) |

Thứ tự này là bắt buộc. Che lương chạy sau mở rộng viết tắt, vì “8tr” phải thành một con số trước khi che được. Che lương chạy trước tách từ, vì ký hiệu `<SALARY>` không được bị tách. Bước 2 và bước 3 chỉ áp cho ba trường chính; tám trường phụ đều được che lương ở bước 4. Ba trường chính giữ nguyên chữ hoa, vì các bộ tách token phân biệt hoa thường; các trường dạng danh sách (bằng cấp, kỹ năng kỹ thuật, phúc lợi) được đưa về chữ thường khi trải phẳng. Chỉ PhoBERT được tách từ, vì PhoBERT học trên văn bản đã tách từ, còn bốn bộ mã hóa kia học trên văn bản chưa tách (mục 2.1). Tiêu đề đứng đầu chuỗi và phúc lợi đứng cuối, để phần nhận dạng nghề luôn nằm ở đoạn đầu. Bước 7 được mô tả ở mục 3.4.1.

Bước 4 là cơ chế chống rò rỉ dữ liệu. Rò rỉ dữ liệu là khi mô hình nhìn thấy thông tin mà lúc dự đoán thật nó không có. Với bài toán lương, đường rò rỉ là chính con số lương được nhắc lại trong văn bản tin đăng. Lỗi này không sinh ra thông báo nào, nó chỉ tạo ra một điểm số đẹp không có giá trị.

Mỗi cột văn bản vì vậy có thêm một bản đã che (masked), trong đó mọi con số lương được thay bằng ký hiệu `<SALARY>`. Hàm `features.resolve_column` là nơi duy nhất quyết định bài toán nào đọc bản nào. Cả hai bài toán đọc cùng chuỗi đã che, và tám trường phụ cũng được che trước khi nối vào chuỗi đầu vào. Cột phúc lợi là cột nhắc lại con số lương nhiều nhất, ở 10,65 % số dòng của tệp gốc (47.707 tin).

Ràng buộc này được giữ bằng hai bộ kiểm thử tự động, `tests/test_no_leak.py` và `tests/test_dl_text.py`. Sau khi che, kiểm tra lại 11 cột bằng biểu thức chính quy cho 0 tin còn con số kèm đồng hoặc USD.

Phép kiểm tra này chưa phủ hết các cách viết lương, và đây là một hạn chế của đề tài. Hàm che nhận ra con số đi kèm đơn vị đồng, triệu hoặc USD. Hàm bỏ sót hai dạng: số tách hàng nghìn không ghi đơn vị (ví dụ 8.000.000) và số viết tắt bằng m hoặc k (ví dụ 12m). Khi đối chiếu văn bản đã che với nhãn lương của chính tin đó, 188 trên 30.279 tin (0,62 %) vẫn còn thấy mức lương của mình: 127 tin ở train, 25 ở dev, 36 ở test. Trên dev, bỏ 25 tin này ra thì MAE của mô hình chốt đổi từ 3,4804 thành 3,4878 triệu đồng. Ảnh hưởng của 127 tin lộ trong train lên quá trình học chưa được đo. Tập ngoài ext37k được che bằng một hàm chặt hơn, chỉ 1 trên 6.161 tin còn thấy mức lương của mình.

### 3.2.3. Phân chia tập dữ liệu

Phép chia chạy hai tầng: train và test theo tỷ lệ 8:2, rồi phần train chia tiếp thành train và dev theo tỷ lệ 9:1, với hạt giống 20260826. Mỗi tầng chia phân tầng theo nhãn ngành, nên cả 16 lớp đều có mặt ở ba tập. Các tin đăng lại có cùng tiêu đề, mô tả và yêu cầu được xếp chung một tập, để một tin không xuất hiện ở cả train và test.

**Bảng 3.5: Kết quả phân chia tập dữ liệu**

| Tập | Số dòng | Tỷ lệ | Tin có công bố lương | Số lớp |
|---|---|---|---|---|
| train | 21.801 | 72,00 % | 21.801 | 16 |
| dev | 2.422 | 8,00 % | 2.422 | 16 |
| test | 6.056 | 20,00 % | 6.056 | 16 |

Tập dev dùng để chọn mô hình và siêu tham số. Tập test không dùng để chọn mô hình và không bao giờ bị biến đổi; các cấu hình trên bảng kết quả được chấm trên test nhiều nhất một lần, từ checkpoint đã lưu. Cái giá của tỷ lệ 9:1 là tập dev mỏng: lớp nhóm_nghề_khác chỉ có 14 dòng trong dev.

Phân phối lớp của dev và test gần như trùng nhau, nhưng train lệch khỏi hai tập này (Bảng 3.6). Kiểm định χ² trên bảng số tin theo lớp và tập cho χ² = 414,44, p < 0,001. Chỉ số ổn định quần thể (PSI) giữa train và dev là 0,0739, giữa train và test là 0,0645, tức lệch nhẹ.

**Bảng 3.6: Tỷ lệ tin theo tập của sáu nhóm ngành lệch nhiều nhất (30.279 tin)**

| Nhóm ngành | train | dev | test |
|---|---|---|---|
| kinh_doanh_bán_hàng_chăm_sóc_khách_hàng | 16,54 | 19,41 | 19,98 |
| du_lịch_nhà_hàng_khách_sạn_dịch_vụ | 7,64 | 12,35 | 11,25 |
| sản_xuất_lao_động_phổ_thông_cơ_khí | 13,75 | 10,61 | 10,93 |
| xây_dựng_kiến_trúc_bất_động_sản | 6,71 | 4,13 | 4,14 |
| công_nghệ_thông_tin_kỹ_thuật_số | 2,81 | 4,58 | 4,57 |
| y_tế_dược_chăm_sóc_sức_khỏe_công_nghệ_sinh_học | 2,24 | 1,36 | 1,39 |

Một khác biệt đo được giữa các tập là tin đăng lại: 11.788 tin train có ít nhất một bản đăng lại trong cùng tập, so với 16 tin ở dev và 186 tin ở test. Đây có thể là một nguyên nhân của độ lệch lớp, nhưng tỷ lệ tin đăng lại theo từng ngành chưa được đo. Đây là một dạng lệch dữ liệu (mục 2.4.3) giữa train và hai tập đánh giá. Mức lương không lệch: trung vị bằng 13,5 triệu ở cả ba tập.

## 3.3. Phân tích khám phá dữ liệu

Mọi con số trong mục này đo trên bộ dữ liệu đã làm sạch, gồm 30.279 tin của cả ba tập. Hai ngoại lệ được ghi rõ phạm vi tại chỗ: tỷ lệ công bố lương (mục 3.3.4) phải đo trước bước lọc, và độ dài token (mục 3.3.5) đo trên train. Mỗi mục con nêu một đặc điểm của dữ liệu, con số cho thấy đặc điểm đó, và lựa chọn của đề tài đi theo nó.

### 3.3.1. Độ lệch lớp

Hình 3.1 cho số tin của 16 nhóm ngành. Lớp lớn nhất là kinh doanh – bán hàng với 5.286 tin, lớp nhỏ nhất là nông nghiệp – năng lượng – môi trường với 183 tin, tỷ lệ lệch 28,9:1. Bốn lớp lớn nhất chiếm 55,5 % dữ liệu, bốn lớp nhỏ nhất chỉ 4,0 %.

![Hình 3.1](../figures/eda/eda-v3-01-lech-lop.png)

**Hình 3.1: Số tin của 16 nhóm ngành nghề (30.279 tin)**

Hệ quả cho việc đánh giá: luôn đoán lớp lớn nhất (học trên train, chấm trên dev 2.422 tin) đã cho accuracy 0,1941 nhưng macro-F1 chỉ 0,0203. Vì vậy độ đo chính của bài toán phân loại là macro-F1, và hàm mất mát có trọng số lớp (mục 2.3.1).

### 3.3.2. Phân bố mức lương

Trên 30.279 tin, 93,0 % công bố lương dưới dạng một khoảng; nhãn là trung điểm của khoảng. Bảng 3.7 tóm tắt phân bố của nhãn lương.

**Bảng 3.7: Phân bố nhãn lương (triệu đồng/tháng, 30.279 tin)**

| Đại lượng | Giá trị |
|---|---|
| Trung bình | 15,57 |
| Độ lệch chuẩn | 11,86 |
| Nhỏ nhất | 1 |
| Tứ phân vị dưới | 10,5 |
| Trung vị | 13,5 |
| Tứ phân vị trên | 17,5 |
| Phân vị 90 % | 25 |
| Phân vị 99 % | 50 |
| Lớn nhất | 500 |

Một nửa số tin trả từ 10,5 đến 17,5 triệu. Trung bình cao hơn trung vị khoảng 2 triệu, vì một số ít tin lương rất cao kéo nó lên: 99 % số tin trả không quá 50 triệu, nhưng tin cao nhất ghi 500 triệu. Độ lệch của phân bố bằng 12,15 trên thang thô (Hình 3.2). Sau phép biến đổi log1p, độ lệch còn 0,04, gần như đối xứng (Hình 3.3). Vì vậy mô hình học trên log1p của lương, và mọi kết quả được quy đổi ngược về triệu đồng.

![Hình 3.2](../figures/eda/eda-v3-02a-luong-thang-tho.png)

**Hình 3.2: Phân bố lương trên thang thô (30.279 tin; trục cắt ở 80 triệu để dễ nhìn)**

![Hình 3.3](../figures/eda/eda-v3-02b-luong-log1p.png)

**Hình 3.3: Phân bố lương sau log1p (30.279 tin)**

### 3.3.3. Lương theo ngành và theo kinh nghiệm

Ngành nói rất ít về lương (Hình 3.4). Trung vị lương của các ngành chỉ trải từ 11 triệu (nhóm nghề khác) đến 17 triệu (công nghệ thông tin), và hộp tứ phân vị của các ngành chồng lên nhau gần hết. Phân rã phương sai của log-lương theo 16 ngành cho eta² = 0,032, tức ngành chỉ giải thích 3,2 % biến thiên của lương.

![Hình 3.4](../figures/eda/eda-v3-03-luong-theo-nganh.png)

**Hình 3.4: Lương theo ngành (30.279 tin; hộp là khoảng tứ phân vị, vạch giữa là trung vị, không vẽ điểm ngoại lai)**

Kinh nghiệm nói nhiều hơn (Hình 3.5). Trung vị lương tăng đều theo số năm kinh nghiệm yêu cầu, từ 11 triệu ở tin không yêu cầu kinh nghiệm lên 25 triệu ở tin yêu cầu trên 3 năm. Sáu nhóm kinh nghiệm giải thích 19,9 % biến thiên của log-lương, gấp khoảng sáu lần ngành; hệ số tương quan hạng Spearman giữa số tháng kinh nghiệm và lương là 0,45.

![Hình 3.5](../figures/eda/eda-v3-04-luong-theo-kinh-nghiem.png)

**Hình 3.5: Lương theo kinh nghiệm yêu cầu (30.279 tin)**

Hệ quả: thông tin quyết định lương nằm rải trong văn bản, nhất là ở trường kinh nghiệm, chứ không nằm ở nhãn ngành. Mô hình lương vì vậy đọc toàn bộ chuỗi 11 cột, trong đó có trường kinh nghiệm (Bảng 3.1), thay vì chỉ dựa vào ngành.

### 3.3.4. Tỷ lệ công bố lương

Trong bộ dữ liệu đã làm sạch, mọi tin đều có công bố lương, vì đó là điều kiện lọc của bước 3 (mục 3.2.1). Tỷ lệ công bố vì vậy chỉ đo được trước bước lọc, trên tệp gốc sau khi xóa trùng khớp (47.707 tin).

Trên tệp gốc, 34.093 trên 47.707 tin có công bố lương, tức 71,5 %. Theo ngành, tỷ lệ này trải từ 58,6 % (nhóm_nghề_khác) đến 76,5 % (du_lịch_nhà_hàng_khách_sạn_dịch_vụ). Tương quan Pearson giữa tỷ lệ công bố và logarit cỡ lớp là 0,610 (p = 0,0122): ngành càng nhỏ càng ít công bố lương.

Hệ quả có hai mặt. Bước 3 cho mỗi tin còn lại một nhãn lương thật, và 28,5 % tin không công bố không được gán nhãn 0. Đổi lại, việc công bố phụ thuộc ngành, nên ở bước 3 các ngành có tỷ lệ công bố thấp mất một phần tin lớn hơn các ngành khác.

![Hình 3.6](../figures/eda/eda-06-cong-bo-luong.png)

**Hình 3.6: Tỷ lệ tin có công bố mức lương theo ngành nghề (tệp gốc, 47.707 tin)**

### 3.3.5. Độ dài văn bản và tỷ lệ bị cắt theo từng bộ mã hóa

Mỗi bộ mã hóa chỉ nhận một chuỗi có độ dài tối đa. Chuỗi dài hơn mặc định bị cắt bỏ phần đuôi. Bảng 3.8 đo độ dài chuỗi ghép 11 cột của 21.801 tin train, bằng chính bộ tách token của từng bộ mã hóa.

**Bảng 3.8: Độ dài chuỗi đầu vào theo bộ mã hóa (train, 21.801 tin)**

| Bộ mã hóa | Độ dài tối đa (token) | Trung vị | p95 | Lớn nhất | Tin dài hơn độ dài tối đa | Token còn giữ nếu cắt bỏ | Số đoạn trung bình mỗi tin |
|---|---|---|---|---|---|---|---|
| PhoBERT | 256 | 290 | 492 | 2.062 | 67,4 % | 78,4 % | 1,72 |
| CafeBERT | 512 | 390 | 659 | 2.011 | 18,7 % | 94,8 % | 1,19 |
| XLM-R | 512 | 390 | 659 | 2.011 | 18,7 % | 94,8 % | 1,19 |
| ViSoBERT | 512 | 378 | 653 | 2.413 | 17,3 % | 94,9 % | 1,18 |
| BamiBERT | 1024 | 370 | 641 | 2.238 | 0,24 % | 99,9 % | 1,00 |

Nếu cắt bỏ, PhoBERT mất phần đuôi của 67,4 % số tin và chỉ giữ 78,4 % số token; CafeBERT mất phần đuôi của 18,7 % số tin. Phần đuôi gồm các trường phụ như kinh nghiệm, ngôn ngữ và phúc lợi (mục 3.2.2). Cắt bỏ cũng không công bằng giữa các bộ mã hóa, vì bộ có giới hạn ngắn mất nhiều văn bản hơn. Đề tài vì vậy chia tin dài thành nhiều đoạn thay cho cắt bỏ (mục 2.1.4), cho cả năm bộ mã hóa; số đoạn trung bình mỗi tin ở cột cuối của Bảng 3.8. Kết quả so sánh hai cách trên dev ở mục 4.4.4.

### 3.3.6. Từ đặc trưng của tiêu đề theo ngành

Mục này hỏi: chỉ nhìn tiêu đề thì các ngành có tách được nhau không. Với mỗi từ trong tiêu đề (sau khi tách từ), đề tài lấy tỷ lệ tin của một ngành có từ đó, trừ đi tỷ lệ ấy ở các ngành còn lại. Từ có hiệu số lớn là từ đặc trưng của ngành. Bảng 3.9 liệt kê ba từ đặc trưng nhất của mỗi ngành, chỉ tính các từ xuất hiện trong ít nhất 20 tiêu đề của ngành.

**Bảng 3.9: Ba từ đặc trưng nhất trong tiêu đề của mỗi ngành (30.279 tin; trong ngoặc: % tiêu đề của ngành có từ đó / % ở các ngành khác)**

| Ngành | Từ đặc trưng |
|---|---|
| Tài chính – kế toán | kế toán (69 / 1), tổng hợp (25 / 1), nội bộ (11 / 0) |
| Ngôn ngữ – dịch thuật | tiếng (61 / 2), phiên dịch (36 / 0), trung (31 / 1) |
| Marketing – truyền thông | marketing (23 / 0), content (10 / 0), tiếp thị (5 / 0) |
| Nhân sự – hành chính | chuyên viên (23 / 9), nhân sự (14 / 0), hành chính (12 / 0) |
| Giáo dục – đào tạo | tư vấn (26 / 5), giáo viên (21 / 0), tuyển sinh (18 / 1) |
| Thiết kế – nghệ thuật | thiết kế (33 / 3), video (15 / 1), editor (15 / 1) |
| Xây dựng – bất động sản | kỹ sư (28 / 3), xây dựng (12 / 0), giám sát (11 / 1) |
| Kỹ thuật điện – điện tử | kỹ thuật (30 / 3), kỹ sư (23 / 4), điện (14 / 1) |
| Nông nghiệp – môi trường | kỹ sư (31 / 4), môi trường (15 / 0), an toàn lao động (13 / 0) |
| Y tế – dược | điều dưỡng (8 / 0), trình dược viên (7 / 0), bác sĩ (7 / 0) |
| Công nghệ thông tin | thiết kế (15 / 5), nhà, trong “nhà phát triển”, “nhà phân tích” (9 / 0), phần mềm (8 / 0) |
| Logistics – vận tải | nhân viên (62 / 44), mua (17 / 0), hàng (17 / 3) |
| Kinh doanh – bán hàng | kinh doanh (25 / 6), nhân viên (55 / 42), khách hàng (13 / 1) |
| Du lịch – nhà hàng | nhân viên (60 / 43), bán (8 / 2), cửa hàng (5 / 0) |
| Sản xuất – lao động phổ thông | nhân viên (56 / 43), kỹ thuật (12 / 3), sản xuất (7 / 0) |
| Nhóm nghề khác | nhân viên (47 / 44); không từ nào khác đủ 20 tiêu đề |

Nhiều ngành có từ riêng rất rõ: 69 % tiêu đề ngành kế toán chứa chữ “kế toán”, trong khi ở các ngành khác chỉ 1 %. Ngược lại, bốn ngành lớn là du lịch, kinh doanh, sản xuất và logistics có từ dẫn đầu hoặc gần đầu là “nhân viên”, một từ có mặt trong hơn 40 % tiêu đề của các ngành khác. Từ riêng của du lịch – nhà hàng lại là “bán” và “cửa hàng”, vốn là từ của bán hàng. Ngành công nghệ thông tin có từ dẫn đầu là “thiết kế”, cũng là từ dẫn đầu của ngành thiết kế – nghệ thuật. Nhóm nghề khác không có từ riêng nào.

Hệ quả: với các ngành lớn và gần nhau, tiêu đề một mình không đủ để phân biệt. Du lịch, kinh doanh và sản xuất cũng là ba ngành của các cặp mà mô hình chốt nhầm nhiều nhất trên dev (mục 4.8.1). Mô hình vì vậy đọc cả mô tả, yêu cầu và tám trường phụ, không chỉ tiêu đề.

## 3.4. Mô tả hệ thống

### 3.4.1. Kiến trúc tổng thể

Hệ thống nhận một tin tuyển dụng thô và trả về hai kết quả: nhóm ngành trong 16 nhóm và mức lương tính bằng triệu đồng mỗi tháng. Tin đi qua bốn khối theo thứ tự.

1. Tiền xử lý. Tin đi qua các bước ở Bảng 3.4 và thành một chuỗi 11 cột đã che lương.

2. Bộ mã hóa đóng băng. CafeBERT tách chuỗi thành token và chia thành các đoạn 512 token. Mỗi đoạn cho một vectơ 1024 chiều cho mỗi token, lấy trung bình bốn lớp ẩn cuối. Token của mọi đoạn được nối liền thành một dãy. Bộ mã hóa không được huấn luyện; các vectơ được tính một lần và lưu lại.

3. Thân RNN dùng chung. Dãy vectơ qua lớp SpatialDropout 0,2, rồi đi song song qua hai nhánh BiGRU và BiLSTM, mỗi nhánh 256 nút ẩn mỗi chiều. Sau mỗi nhánh là một lớp tích chập một chiều, rồi gộp trung bình và gộp cực đại, bỏ qua phần đệm. Lớp tích chập có cửa sổ 3, 64 kênh và hàm kích hoạt GELU. Bốn vectơ gộp được ghép thành một vectơ 256 chiều.

4. Hai đầu ra. Mỗi đầu có lớp chuẩn hóa LayerNorm, một lớp kết nối đầy đủ 256 nút với GELU và dropout 0,3, rồi lớp ra: 16 giá trị cho ngành, một giá trị cho log1p của lương. Lương dự đoán được quy đổi ngược về triệu đồng.

Mô hình học bằng hàm mất mát (2.1), với trọng số lớp và trọng số theo khoảng lương như mô tả ở mục 2.3. Sai số lương chỉ tính trên tin có công bố lương. Các siêu tham số huấn luyện được liệt kê ở mục 4.2. Mỗi đầu ra giữ trọng số ở epoch tốt nhất của riêng nó trên dev: đầu ngành ở epoch 19 theo macro-F1, đầu lương ở epoch 78 theo MAE.

### 3.4.2. Phần kế thừa

Đề tài kế thừa hai thành phần.

Bộ mã hóa tiền huấn luyện. Năm bộ mã hóa PhoBERT, CafeBERT, ViSoBERT, XLM-R và BamiBERT (mục 2.1) được dùng nguyên trọng số đã công bố, không huấn luyện lại.

Đầu mạng BiGRU‖BiLSTM→CNN của Tran, Vo và Luu [14]. Bài báo dùng đầu mạng này để dự đoán chức danh từ mô tả công việc tiếng Việt, trên các bộ mã hóa mBERT, XLM-R, PhoBERT và DistilBERT. Đề tài giữ cách ghép hai nhánh BiGRU và BiLSTM song song, lớp tích chập sau mỗi nhánh, và hai phép gộp trung bình và cực đại (mục 2.2.2).

### 3.4.3. Phần cải tiến

Trên phần kế thừa, đề tài thêm năm thay đổi, mỗi thay đổi xuất phát từ một đặc điểm của dữ liệu đã đo ở mục 3.2 và 3.3.

1. Học đa nhiệm ngành và lương. Một thân RNN dùng chung, hai đầu ra (mục 2.2.3). Hai bài toán đọc cùng một tin và cùng 30.279 tin đã làm sạch, nên một mô hình phục vụ được cả hai.

2. Che lương chống rò rỉ. Con số lương trong 11 cột được thay bằng ký hiệu trước khi vào bộ mã hóa (mục 3.2.2), vì cột phúc lợi nhắc lại con số lương ở 10,65 % số dòng. Hàm che còn sót 0,62 % số tin (mục 3.2.2).

3. Chia đoạn cho tin dài. Tin dài hơn độ dài tối đa được chia đoạn thay vì cắt bỏ (mục 2.1.4), vì với CafeBERT 18,7 % tin train dài hơn 512 token (Bảng 3.8).

4. Hàm mất mát cho lệch lớp và lương lệch phải. Trọng số lớp hiệu dụng và làm mịn nhãn cho bài toán ngành; log1p, SmoothL1 và trọng số theo khoảng lương cho bài toán lương (mục 2.3), vì tỷ lệ lệch lớp là 28,9:1 và độ lệch phân bố lương thô là 12,15.

5. So sánh năm bộ mã hóa trên cùng cấu hình. Cùng dữ liệu, cùng đầu mạng, cùng siêu tham số, chỉ đổi bộ mã hóa; kết quả ở Chương 4.

**Bảng 3.10: Phần kế thừa và phần cải tiến của hệ thống**

| Thành phần | Kế thừa | Cải tiến của đề tài |
|---|---|---|
| Bộ mã hóa | Năm bộ mã hóa tiền huấn luyện, đóng băng | So sánh cả năm trên cùng cấu hình; trung bình bốn lớp ẩn cuối |
| Đầu vào | Văn bản tin tuyển dụng | Ghép 11 cột, che số lương |
| Tin dài | — | Chia đoạn thay vì cắt bỏ |
| Đầu mạng | BiGRU‖BiLSTM→CNN, gộp trung bình và cực đại [14] | Thân dùng chung cho hai đầu ra |
| Bài toán | Phân loại | Phân loại ngành và ước lượng lương trong một mô hình |
| Hàm mất mát | — | CE có trọng số lớp và làm mịn nhãn; SmoothL1 có trọng số khoảng lương; α = 5 |
