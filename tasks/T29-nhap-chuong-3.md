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
> - Tin gần trùng train (Jaccard ≥ 0,9): `artifacts/eda/near_dup_{test,dev}-splits-sal17-11c.json`; điểm dev tách sạch/gần trùng: `artifacts/eda/near_dup_dev_score-splits-sal17-11c.json` (đo 2026-12-04, T21).
> - Lỗ hổng che lương (188 tin, 127/25/36): `artifacts/eda/mask-leak-v3.json`; MAE dev có và không có tin lộ: `artifacts/eda/mask-leak-impact-dev.json`; ext37k 1/6.161: `artifacts/eda/mask-leak-ext37k.json` (đo 2026-12-04, task T33).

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

#### 3.2.3. Cơ chế chống rò rỉ dữ liệu

Rò rỉ dữ liệu là khi mô hình nhìn thấy thông tin mà lúc dự đoán thật nó không có. Với
bài toán lương, đường rò rỉ là chính con số lương được nhắc lại trong văn bản tin đăng.
Lỗi này không sinh ra thông báo nào, nó chỉ tạo ra một điểm số đẹp không có giá trị.

Mỗi cột văn bản vì vậy có thêm một bản đã che (masked), trong đó mọi con số lương được
thay bằng ký hiệu `<SALARY>`. Hàm features.resolve_column là nơi duy nhất quyết định bài
toán nào đọc bản nào. Trên lược đồ v3, cả hai bài toán đọc cùng chuỗi đã che, và tám
trường phụ cũng được che trước khi nối vào chuỗi đầu vào. Cột phúc lợi là cột nhắc lại
con số lương nhiều nhất, ở 10,65 % số dòng của tệp gốc (47.707 tin).

Ràng buộc này được giữ bằng hai bộ kiểm thử tự động, tests/test_no_leak.py và
tests/test_dl_text.py. Sau khi che, kiểm tra lại 11 cột bằng biểu thức chính quy cho 0
tin còn con số kèm đồng hoặc USD.

Phép kiểm tra này chưa phủ hết các cách viết lương, và đây là một hạn chế của đề tài. Hàm
che nhận ra con số đi kèm đơn vị đồng, triệu hoặc USD. Hàm bỏ sót hai dạng: số tách hàng
nghìn không ghi đơn vị (ví dụ `8.000.000`) và số viết tắt bằng m hoặc k (ví dụ `12m`).
Khi đối chiếu văn bản đã che với nhãn lương của chính tin đó, 188 trên 30.279 tin (0,62 %)
vẫn còn thấy mức lương của mình: 127 tin ở train, 25 ở dev, 36 ở test. Trên dev, bỏ 25 tin
này ra thì MAE của mô hình chốt đổi từ 3,4804 thành 3,4878 triệu đồng. Ảnh hưởng của 127
tin lộ trong train lên quá trình học chưa được đo. Tập ngoài ext37k được che bằng một hàm
chặt hơn, chỉ 1 trên 6.161 tin còn thấy mức lương của mình.

#### 3.2.4. Tiền xử lý tiếng Việt

Các bộ mã hóa tách văn bản thành đơn vị con rồi tra trong bảng nhúng đã học từ kho văn
bản đã chuẩn hóa. Văn bản lệch khỏi dạng đó không gây lỗi, nó chỉ vỡ thành những mảnh
hiếm và cho vectơ kém hơn. Các bước ở Bảng 3.5 đưa văn bản về đúng dạng mà bộ mã hóa đã
học, theo đúng thứ tự trong bảng.

Bảng 3.5: Các bước xử lý văn bản trước khi vào bộ mã hóa

| | Bước | Ví dụ | Áp dụng cho |
|---|---|---|---|
| 1 | Chuẩn hóa Unicode NFC, bỏ ký tự điều khiển, gộp khoảng trắng | e + hai dấu tổ hợp → ế | Mọi bộ mã hóa |
| 2 | Chuẩn hóa vị trí dấu thanh | hòa = hoà; thúy = thuý | Mọi bộ mã hóa |
| 3 | Mở rộng từ viết tắt | NV → nhân viên; BHXH → bảo hiểm xã hội | Mọi bộ mã hóa |
| 4 | Che con số lương | 18 triệu → `<SALARY>` | Mọi bộ mã hóa, cả hai bài toán |
| 5 | Tách từ (underthesea) | nhân viên → nhân_viên | Chỉ PhoBERT |
| 6 | Ghép 11 cột: tiêu đề . mô tả . yêu cầu, rồi tám trường phụ có nhãn, phúc lợi đứng cuối | … yêu cầu . Địa điểm: … . Phúc lợi: … | Mọi bộ mã hóa |
| 7 | Tách đơn vị con, chia đoạn theo độ dài tối đa | — | 256 token (PhoBERT), 512 (CafeBERT, XLM-R, ViSoBERT), 1024 (BamiBERT) |

Thứ tự này là bắt buộc. Che lương chạy sau mở rộng viết tắt, vì "8tr" phải thành một con
số trước khi che được. Che lương chạy trước tách từ, vì ký hiệu `<SALARY>` không được bị
tách. Bước 2 và bước 3 chỉ áp cho ba trường chính; tám trường phụ đều được che lương ở
bước 4. Ba trường chính giữ nguyên chữ hoa, vì các bộ tách token phân biệt hoa thường;
các trường dạng danh sách (bằng cấp, kỹ năng kỹ thuật, phúc lợi) được đưa về chữ thường
khi trải phẳng. Chỉ PhoBERT
được tách từ, vì PhoBERT học trên văn bản đã tách từ, còn bốn bộ mã hóa kia học trên văn
bản chưa tách (mục 2.1). Tiêu đề đứng đầu chuỗi và phúc lợi đứng cuối, để phần nhận dạng
nghề luôn nằm ở đoạn đầu. Bước 7 được mô tả ở mục 3.4.1.

#### 3.2.5. Phân chia tập dữ liệu

Phép chia chạy hai tầng: train và test theo tỷ lệ 8:2, rồi phần train chia tiếp thành
train và dev theo tỷ lệ 9:1, với hạt giống 20260826. Mỗi tầng chia phân tầng theo nhãn
ngành, nên cả 16 lớp đều có mặt ở ba tập. Các tin đăng lại có cùng tiêu đề, mô tả và yêu
cầu được xếp chung một tập, để một tin không xuất hiện ở cả train và test.

Cách xếp chung này chỉ bắt các tin giống hệt nhau sau khi bỏ chữ hoa, dấu thanh và dấu
câu, nên tin gần trùng vẫn có thể nằm ở hai tập. Độ giống của hai tin được đo bằng hệ số
Jaccard: số từ chung chia cho tổng số từ khác nhau của tiêu đề, mô tả và yêu cầu. Có 710
trên 6.056 tin test (11,72 %) và 280 trên 2.422 tin dev (11,56 %) giống một tin train từ
90 % trở lên. Ở các cặp này của test, nhãn ngành chỉ trùng 30,9 %, còn mức lương trùng
82,5 %. Vì vậy phần gần trùng không làm điểm phân loại cao lên: trên dev, macro-F1 của mô
hình chốt là 0,4747 ở 280 tin gần trùng và 0,6551 ở 2.142 tin còn lại. Điểm lương thì
lạc quan hơn: MAE trên cả dev là 3,480 triệu, trên phần không gần trùng là 3,703 triệu.
Đây là một hạn chế của phép chia. Tập test được giữ nguyên, không bỏ các tin này.

Bảng 3.6: Kết quả phân chia tập dữ liệu

| Tập | Số dòng | Tỷ lệ | Tin có công bố lương | Số lớp |
|---|---|---|---|---|
| train | 21.801 | 72,00 % | 21.801 | 16 |
| dev | 2.422 | 8,00 % | 2.422 | 16 |
| test | 6.056 | 20,00 % | 6.056 | 16 |

Tập dev dùng để chọn mô hình và siêu tham số. Tập test không dùng để chọn mô hình và
không bao giờ bị biến đổi; các cấu hình trên bảng kết quả được chấm trên test nhiều nhất
một lần, từ checkpoint đã lưu. Cái giá của tỷ lệ 9:1 là tập dev mỏng: lớp nhóm_nghề_khác
chỉ có 14 dòng trong dev.

Phân phối lớp của dev và test gần như trùng nhau, nhưng train lệch khỏi hai tập này
(Bảng 3.7). Kiểm định χ² trên bảng số tin theo lớp và tập cho χ² = 414,44, p < 0,001. Chỉ
số ổn định quần thể (PSI) giữa train và dev là 0,0739, giữa train và test là 0,0645, tức
lệch nhẹ.

Bảng 3.7: Tỷ lệ tin theo tập của sáu nhóm ngành lệch nhiều nhất (v3, 30.279 tin)

| Nhóm ngành | train (%) | dev (%) | test (%) |
|---|---|---|---|
| kinh_doanh_bán_hàng_chăm_sóc_khách_hàng | 16,54 | 19,41 | 19,98 |
| du_lịch_nhà_hàng_khách_sạn_dịch_vụ | 7,64 | 12,35 | 11,25 |
| sản_xuất_lao_động_phổ_thông_cơ_khí | 13,75 | 10,61 | 10,93 |
| xây_dựng_kiến_trúc_bất_động_sản | 6,71 | 4,13 | 4,14 |
| công_nghệ_thông_tin_kỹ_thuật_số | 2,81 | 4,58 | 4,57 |
| y_tế_dược_chăm_sóc_sức_khỏe_công_nghệ_sinh_học | 2,24 | 1,36 | 1,39 |

Một khác biệt đo được giữa các tập là tin đăng lại: 11.788 tin train có ít nhất một bản
đăng lại trong cùng tập, so với 16 tin ở dev và 186 tin ở test. Đây có thể là một nguyên
nhân của độ lệch lớp, nhưng tỷ lệ tin đăng lại theo từng ngành chưa được đo. Đây là
một dạng lệch dữ liệu (mục 2.5.3) giữa train và hai tập đánh giá. Mức lương không lệch:
trung vị bằng 13,5 triệu ở cả ba tập.

### 3.3. Phân tích khám phá dữ liệu

Mọi con số trong mục này đo trên bộ dữ liệu v3, gồm 30.279 tin của cả ba tập, tức dữ
liệu sau khi đã làm sạch. Hai ngoại lệ được ghi rõ phạm vi tại chỗ: tỷ lệ công bố lương
(mục 3.3.3) phải đo trước bước lọc, và độ dài token (mục 3.3.4) đo trên train.

#### 3.3.1. Độ lệch lớp

Bảng 3.8: Số tin của 16 nhóm ngành nghề (v3, 30.279 tin)

| Nhóm ngành nghề | Số tin | Tỷ lệ |
|---|---|---|
| kinh_doanh_bán_hàng_chăm_sóc_khách_hàng | 5.286 | 17,5 % |
| marketing_truyền_thông_quảng_cáo_nội_dung | 3.987 | 13,2 % |
| sản_xuất_lao_động_phổ_thông_cơ_khí | 3.917 | 12,9 % |
| tài_chính_kế_toán_ngân_hàng_bảo_hiểm | 3.620 | 12,0 % |
| du_lịch_nhà_hàng_khách_sạn_dịch_vụ | 2.646 | 8,7 % |
| thiết_kế_nghệ_thuật_giải_trí_truyền_hình_báo_chí | 2.150 | 7,1 % |
| nhân_sự_hành_chính_pháp_chế_tư_vấn | 1.957 | 6,5 % |
| xây_dựng_kiến_trúc_bất_động_sản | 1.813 | 6,0 % |
| logistics_vận_tải_chuỗi_cung_ứng | 1.130 | 3,7 % |
| công_nghệ_thông_tin_kỹ_thuật_số | 1.001 | 3,3 % |
| kỹ_thuật_điện_điện_tử_viễn_thông | 806 | 2,7 % |
| giáo_dục_đào_tạo_nghiên_cứu | 765 | 2,5 % |
| y_tế_dược_chăm_sóc_sức_khỏe_công_nghệ_sinh_học | 605 | 2,0 % |
| ngôn_ngữ_dịch_thuật | 222 | 0,7 % |
| nhóm_nghề_khác | 191 | 0,6 % |
| nông_nghiệp_năng_lượng_môi_trường | 183 | 0,6 % |
| Tổng | 30.279 | 100 % |

Lớp lớn nhất có 5.286 tin, lớp nhỏ nhất 183 tin, tỷ lệ lệch 28,9:1. Bốn lớp lớn nhất
chiếm 55,5 % dữ liệu, bốn lớp nhỏ nhất chỉ 4,0 %.

> ⛔ **CHƯA CÓ SỐ LIỆU** (T27): hệ số Gini và độ dốc Zipf của cỡ lớp trên v3.

Hệ quả cho việc đánh giá: luôn đoán lớp lớn nhất (học trên train, chấm trên dev 2.422
tin) đã cho accuracy 0,1941 nhưng macro-F1 chỉ 0,0203. Vì vậy độ đo chính của bài toán
phân loại là macro-F1, và hàm mất mát có trọng số lớp (mục 2.3).

> ⛔ **CHƯA CÓ SỐ LIỆU** (T27): Hình 3.1 phân bố số tin theo ngành trên v3 (hình hiện có đo trên 47.707 tin).

#### 3.3.2. Phân bố mức lương

Trên 30.279 tin v3, 93,0 % công bố lương dưới dạng một khoảng; nhãn là trung điểm của
khoảng. Trung vị lương là 13,5 triệu ở cả ba tập, tứ phân vị dưới 10,5 triệu, tứ phân vị
trên 17,5 triệu.

> ⛔ **CHƯA CÓ SỐ LIỆU** (T27): trung bình, giá trị lớn nhất và các phân vị p01–p99 của lương trên v3.

Phân bố lệch phải nặng: độ lệch (skewness) bằng 12,15 trên thang thô. Sau phép biến đổi
log1p, độ lệch còn 0,04, gần như đối xứng. Vì vậy mô hình học trên log1p của lương và mọi
kết quả được quy đổi ngược về triệu đồng.

Ngành nghề gần như không nói gì về lương: phân rã phương sai của log-lương theo 16 ngành
cho eta² = 0,032, tức ngành chỉ giải thích 3,2 % biến thiên. Phần còn lại của biến thiên
nằm ngoài nhãn ngành, nên mô hình lương đọc toàn bộ văn bản tin đăng thay vì chỉ dựa vào
ngành.

> ⛔ **CHƯA CÓ SỐ LIỆU** (T27): Hình 3.2 phân bố lương trước và sau log1p trên v3.

#### 3.3.3. Tỷ lệ công bố lương

Trên v3, mọi tin đều có công bố lương, vì đó là điều kiện lọc của bước 3 (mục 3.2.2). Tỷ
lệ công bố vì vậy chỉ đo được trước bước lọc, trên tệp gốc sau khi xóa trùng khớp (47.707
tin).

Trên tệp gốc, 34.093 trên 47.707 tin có công bố lương, tức 71,5 %. Theo ngành, tỷ lệ này
trải từ 58,6 % (nhóm_nghề_khác) đến 76,5 % (du_lịch_nhà_hàng_khách_sạn_dịch_vụ). Tương quan
Pearson giữa tỷ lệ công bố và logarit cỡ lớp là 0,610 (p = 0,0122): ngành càng nhỏ càng ít
công bố lương.

Hệ quả có hai mặt. Bước 3 cho mỗi tin trong v3 một nhãn lương thật, và 28,5 % tin không
công bố không được gán nhãn 0. Đổi lại, việc công bố phụ thuộc ngành, nên ở bước 3 các
ngành có tỷ lệ công bố thấp mất một phần tin lớn hơn các ngành khác.

Hình 3.3: Tỷ lệ tin có công bố mức lương theo ngành nghề (tệp gốc, 47.707 tin) — `docs/figures/eda/eda-06-cong-bo-luong.png`

#### 3.3.4. Độ dài văn bản và tỷ lệ bị cắt theo từng bộ mã hóa

Mỗi bộ mã hóa chỉ nhận một chuỗi có độ dài tối đa. Chuỗi dài hơn mặc định bị cắt bỏ phần
đuôi. Bảng 3.9 đo độ dài chuỗi ghép 11 cột của 21.801 tin train v3, bằng chính bộ tách
token của từng bộ mã hóa.

Bảng 3.9: Độ dài chuỗi đầu vào theo bộ mã hóa (train v3, 21.801 tin)

| Bộ mã hóa | Độ dài tối đa (token) | Trung vị | p95 | Lớn nhất | Tin dài hơn độ dài tối đa | Token còn giữ nếu cắt bỏ | Số đoạn trung bình mỗi tin |
|---|---|---|---|---|---|---|---|
| PhoBERT | 256 | 290 | 492 | 2.062 | 67,4 % | 78,4 % | 1,72 |
| CafeBERT | 512 | 390 | 659 | 2.011 | 18,7 % | 94,8 % | 1,19 |
| XLM-R | 512 | 390 | 659 | 2.011 | 18,7 % | 94,8 % | 1,19 |
| ViSoBERT | 512 | 378 | 653 | 2.413 | 17,3 % | 94,9 % | 1,18 |
| BamiBERT | 1024 | 370 | 641 | 2.238 | 0,24 % | 99,9 % | 1,00 |

Nếu cắt bỏ, PhoBERT mất phần đuôi của 67,4 % số tin và chỉ giữ 78,4 % số token; CafeBERT
mất phần đuôi của 18,7 % số tin. Phần đuôi gồm các trường phụ như kinh nghiệm, ngôn ngữ
và phúc lợi (mục 3.2.4). Cắt bỏ cũng không công bằng giữa các bộ mã hóa, vì bộ có giới
hạn ngắn mất nhiều văn bản hơn. Đề tài vì vậy chia tin dài thành nhiều đoạn thay cho cắt
bỏ (mục 2.1.4), cho cả năm bộ mã hóa; số đoạn trung bình mỗi tin ở cột cuối của Bảng 3.9.
Kết quả so sánh hai cách trên dev ở mục 4.4.4.

> ⛔ **CHƯA CÓ SỐ LIỆU** (T27): Hình 3.4 phân bố độ dài token trên v3 (hình hiện có `eda-07-do-dai-token.png` đo trên tập chia cũ).

### 3.4. Mô tả hệ thống

#### 3.4.1. Kiến trúc tổng thể

Hệ thống nhận một tin tuyển dụng thô và trả về hai kết quả: nhóm ngành trong 16 nhóm và
mức lương tính bằng triệu đồng mỗi tháng. Tin đi qua bốn khối theo thứ tự.

1. **Tiền xử lý.** Tin đi qua các bước ở Bảng 3.5 và thành một chuỗi 11 cột đã che lương.
2. **Bộ mã hóa đóng băng.** CafeBERT tách chuỗi thành token và chia thành các đoạn 512
   token. Mỗi đoạn cho một vectơ 1024 chiều cho mỗi token, lấy trung bình bốn lớp ẩn
   cuối. Token của mọi đoạn được nối liền thành một dãy. Bộ mã hóa không được huấn luyện;
   các vectơ được tính một lần và lưu lại.
3. **Thân RNN dùng chung.** Dãy vectơ qua lớp SpatialDropout 0,2, rồi đi song song qua hai
   nhánh BiGRU và BiLSTM, mỗi nhánh 256 nút ẩn mỗi chiều. Sau mỗi nhánh là một lớp tích
   chập một chiều, rồi gộp trung bình và gộp cực đại, bỏ qua phần đệm. Lớp tích chập có
   cửa sổ 3, 64 kênh và hàm kích hoạt GELU. Bốn vectơ gộp được ghép thành một vectơ 256
   chiều.
4. **Hai đầu ra.** Mỗi đầu có lớp chuẩn hóa LayerNorm, một lớp kết nối đầy đủ 256 nút với
   GELU và dropout 0,3, rồi lớp ra: 16 giá trị cho ngành, một giá trị cho log1p của lương.
   Lương dự đoán được quy đổi ngược về triệu đồng.

> ⛔ **HÌNH CHƯA CÓ**: Hình 3.5 kiến trúc tổng thể. Không hình nào trong `docs/figures/` vẽ mô hình chốt (h256, c64); chờ tác giả chọn.

Mô hình học bằng hàm mất mát (2.1), với trọng số lớp và trọng số theo khoảng lương như mô
tả ở mục 2.3. Sai số lương chỉ tính trên tin có công bố lương. Các siêu tham số huấn
luyện được liệt kê ở mục 4.2. Mỗi đầu ra giữ trọng số ở epoch tốt nhất của riêng nó trên
dev: đầu ngành ở epoch 19 theo macro-F1, đầu lương ở epoch 78 theo MAE.

#### 3.4.2. Phần kế thừa

Đề tài kế thừa hai thành phần.

- **Bộ mã hóa tiền huấn luyện.** Năm bộ mã hóa PhoBERT, CafeBERT, ViSoBERT, XLM-R và
  BamiBERT (mục 2.1) được dùng nguyên trọng số đã công bố, không huấn luyện lại.
- **Đầu mạng BiGRU‖BiLSTM→CNN của Tran, Vo và Luu [14].** Bài báo dùng đầu mạng này để dự
  đoán chức danh từ mô tả công việc tiếng Việt, trên các bộ mã hóa mBERT, XLM-R, PhoBERT
  và DistilBERT. Đề tài giữ cách ghép hai nhánh BiGRU và BiLSTM song song, lớp tích chập
  sau mỗi nhánh, và hai phép gộp trung bình và cực đại (mục 2.2.2).

> ✍️ **CẦN VIẾT TAY**: siêu tham số gốc của [14] (số nút ẩn, số kênh tích chập, dropout) nếu tác giả muốn so với cấu hình của đề tài.

#### 3.4.3. Phần cải tiến

Trên phần kế thừa, đề tài thêm năm thay đổi, mỗi thay đổi xuất phát từ một đặc điểm của dữ
liệu đã đo ở mục 3.2 và 3.3.

1. **Học đa nhiệm ngành và lương.** Một thân RNN dùng chung, hai đầu ra (mục 2.2.3). Hai
   bài toán đọc cùng một tin và cùng 30.279 tin của v3, nên một mô hình phục vụ được cả
   hai.
2. **Che lương chống rò rỉ.** Con số lương trong 11 cột được thay bằng ký hiệu trước khi
   vào bộ mã hóa (mục 3.2.3), vì cột phúc lợi nhắc lại con số lương ở 10,65 % số dòng.
   Hàm che còn sót 0,62 % số tin (mục 3.2.3).
3. **Chia đoạn cho tin dài.** Tin dài hơn độ dài tối đa được chia đoạn thay vì cắt bỏ
   (mục 2.1.4), vì với CafeBERT 18,7 % tin train dài hơn 512 token (Bảng 3.9).
4. **Hàm mất mát cho lệch lớp và lương lệch phải.** Trọng số lớp hiệu dụng và làm mịn nhãn
   cho bài toán ngành; log1p, SmoothL1 và trọng số theo khoảng lương cho bài toán lương
   (mục 2.3), vì tỷ lệ lệch lớp là 28,9:1 và độ lệch phân bố lương thô là 12,15.
5. **So sánh năm bộ mã hóa trên cùng cấu hình.** Cùng dữ liệu, cùng đầu mạng, cùng siêu
   tham số, chỉ đổi bộ mã hóa; kết quả ở Chương 4.

Bảng 3.10: Phần kế thừa và phần cải tiến của hệ thống

| Thành phần | Kế thừa | Cải tiến của đề tài |
|---|---|---|
| Bộ mã hóa | Năm bộ mã hóa tiền huấn luyện, đóng băng | So sánh cả năm trên cùng cấu hình; trung bình bốn lớp ẩn cuối |
| Đầu vào | Văn bản tin tuyển dụng | Ghép 11 cột, che số lương |
| Tin dài | — | Chia đoạn thay vì cắt bỏ |
| Đầu mạng | BiGRU‖BiLSTM→CNN, gộp trung bình và cực đại [14] | Thân dùng chung cho hai đầu ra |
| Bài toán | Phân loại | Phân loại ngành và ước lượng lương trong một mô hình |
| Hàm mất mát | — | CE có trọng số lớp và làm mịn nhãn; SmoothL1 có trọng số khoảng lương; α = 5 |
