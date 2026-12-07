# T27 — Đo lại phân tích dữ liệu trên dữ liệu sạch v3 (Rule 8 mới)

Rule 8 đổi ngày 2026-11-30: số mô tả đo trên `splits-sal17-11c` (train+dev+test, 30.279 tin).

- [ ] `scripts/analyze_data.py` đọc v3 thay cho `data/raw/VietJobs.csv`
- [ ] Chạy lại, vẽ lại hình `docs/figures/eda/`
- [ ] Viết lại `docs/05-phan-tich-du-lieu.md`
- [x] Viết lại mục 3.3 của Chương 3 (Doc và `docs/bao-cao/04-chuong-3-phuong-phap.md`), 2026-12-07
- [ ] Sửa các câu nhắc "47.707" làm phạm vi phân tích mô tả

**Xong khi:** chữ và hình cùng một lần chạy trên v3; `pytest -q` xanh.

## Nhật ký
- 2026-11-30: tạo từ T26.
- 2026-12-02: số Ch1 đo tạm trên v3 vào `artifacts/eda/ch1-v3.json` (lệch lớp, skew, tỷ lệ khoảng, eta², ví dụ tiêu đề); T27 phải tái sinh các số này từ `analyze_data.py`.
- 2026-12-07: tác giả chọn làm T27 để viết mục 3.3, thêm ba phép đo: lương theo ngành, lương theo kinh nghiệm, từ đặc trưng của tiêu đề theo ngành. Chép `train.csv`, `test.csv` của `splits-sal17-11c` từ trnghia-macbook về (chỉ đọc; `dev.csv` hai máy trùng sha256). Viết `scripts/eda_v3.py` (dùng lại hàm đo và cách vẽ của `analyze_data.py`) → `artifacts/eda/eda-v3.json` + bốn hình `docs/figures/eda/eda-v3-*.png`. `analyze_data.py` chưa đổi nguồn; `docs/05` chưa viết lại.
- 2026-12-07: tác giả duyệt nháp 3.3, ghi lên Doc. Sao lưu trước khi ghi: `1Gl6fgDGMmHx8NegcAiILq84hMkmHJ86LvqFFlMZpZ0M`. Doc tạm chứa ảnh (lấy contentUri): `1uTkD1rtTs_49ncBEI2YKB9vlNoqfqL1rlaDBhopBaLM`, giữ lại chờ tác giả cho xóa. Mục 3.3 giờ gồm 3.3.1–3.3.6; thêm Bảng 3.7 (phân bố lương), Bảng 3.9 (từ đặc trưng), Hình 3.1–3.5; Hình 3.6 là eda-06 (ô trống cũ nay có ảnh); bảng cỡ lớp cũ đổi thành Hình 3.1; Bảng 3.9 cũ → 3.10; tham chiếu mục 3.3.3→3.3.4, 3.3.4→3.3.5; mục lục tay cập nhật. Xuất PDF xem trang 24–33 của báo cáo: bố cục đúng, Bảng 3.9 vắt qua hai trang. Repo `04-chuong-3-phuong-phap.md` chép lại từ Doc (cũng nhận hai sửa của tác giả ở 3.1 và Bảng 3.6). Danh mục bảng/hình tự động cần tác giả bấm cập nhật trong Doc.
- 2026-12-07: tác giả duyệt ba sửa theo bảng mức cần thiết của mục 3.3 (giữ bảng từ đặc trưng). (1) Câu kết 3.3.3 chỉ nói mối liên hệ quan sát được, không nói trường kinh nghiệm làm mô hình tốt hơn. (2) Bỏ mục 3.3.4 Tỷ lệ công bố lương và Hình 3.6; 71,5 %, khoảng 58,6–76,5 % theo ngành và Pearson 0,610 chuyển vào bước 3 ở 3.2.1, thêm câu về phạm vi nghiên cứu. (3) Số đuôi lương (1.948 tin trên IQR, 13 tin > 200 triệu, 115 tin < 2 triệu) chuyển từ 3.2.1 sang 3.3.2; 3.2.1 giữ một câu trỏ sang. Mục 3.3.5, 3.3.6 thành 3.3.4, 3.3.5 (mục lục tay, đề mục tay, tham chiếu ở 2.x CafeBERT và đoạn mở 3.3). Sao lưu `1xz6qR_8PpxUOFKS15p1MW5eVPuqE7P1wdvP3a0XkLgA`; từ nay tác giả bỏ bước sao lưu. PDF trang báo cáo 19–28 xem lại: đúng. Repo khớp Doc 127/127 dòng. `eda-06-cong-bo-luong.png` không còn được báo cáo dùng.

## Nháp mục 3.3 (2026-12-07, đã duyệt và ghi lên Doc)

Số bảng, số hình ghi tạm `Bảng 3.a`, `Hình 3.a…`; đánh số thật khi ghi lên Doc (còn chờ quyết định
bỏ Bảng 3.2, 3.3 ở T37). Mục 3.3.4 và 3.3.5 giữ nguyên chữ hiện tại (3.3.3 và 3.3.4 cũ).

### 3.3. Phân tích khám phá dữ liệu

Mọi con số trong mục này đo trên bộ dữ liệu đã làm sạch, gồm 30.279 tin của cả ba tập. Hai ngoại
lệ được ghi rõ phạm vi tại chỗ: tỷ lệ công bố lương (mục 3.3.4) phải đo trước bước lọc, và độ dài
token (mục 3.3.5) đo trên train. Mỗi mục con nêu một đặc điểm của dữ liệu, con số cho thấy đặc
điểm đó, và lựa chọn của đề tài đi theo nó.

#### 3.3.1. Độ lệch lớp

Hình 3.a cho số tin của 16 nhóm ngành. Lớp lớn nhất là kinh doanh – bán hàng với 5.286 tin, lớp
nhỏ nhất là nông nghiệp – năng lượng – môi trường với 183 tin, tỷ lệ lệch 28,9:1. Bốn lớp lớn
nhất chiếm 55,5 % dữ liệu, bốn lớp nhỏ nhất chỉ 4,0 %.

![](../docs/figures/eda/eda-v3-01-lech-lop.png)
**Hình 3.a: Số tin của 16 nhóm ngành nghề (30.279 tin)** — thay cho Bảng 3.7 hiện tại.

Hệ quả cho việc đánh giá: luôn đoán lớp lớn nhất (học trên train, chấm trên dev 2.422 tin) đã cho
accuracy 0,1941 nhưng macro-F1 chỉ 0,0203. Vì vậy độ đo chính của bài toán phân loại là macro-F1,
và hàm mất mát có trọng số lớp (mục 2.3.1).

#### 3.3.2. Phân bố mức lương

Trên 30.279 tin, 93,0 % công bố lương dưới dạng một khoảng; nhãn là trung điểm của khoảng. Bảng
3.a tóm tắt phân bố của nhãn lương.

**Bảng 3.a: Phân bố nhãn lương (triệu đồng/tháng, 30.279 tin)**

| Trung bình | Độ lệch chuẩn | Nhỏ nhất | Tứ phân vị dưới | Trung vị | Tứ phân vị trên | Phân vị 90 % | Phân vị 99 % | Lớn nhất |
|---|---|---|---|---|---|---|---|---|
| 15,57 | 11,86 | 1 | 10,5 | 13,5 | 17,5 | 25 | 50 | 500 |

Một nửa số tin trả từ 10,5 đến 17,5 triệu. Trung bình cao hơn trung vị khoảng 2 triệu, vì một số
ít tin lương rất cao kéo nó lên: 99 % số tin trả không quá 50 triệu, nhưng tin cao nhất ghi 500
triệu. Độ lệch của phân bố bằng 12,15 trên thang thô (Hình 3.b). Sau phép biến đổi log1p, độ lệch
còn 0,04, gần như đối xứng (Hình 3.c). Vì vậy mô hình học trên log1p của lương, và mọi kết quả
được quy đổi ngược về triệu đồng.

![](../docs/figures/eda/eda-v3-02a-luong-thang-tho.png)
**Hình 3.b: Phân bố lương trên thang thô (30.279 tin; trục cắt ở 80 triệu để dễ nhìn)**

![](../docs/figures/eda/eda-v3-02b-luong-log1p.png)
**Hình 3.c: Phân bố lương sau log1p (30.279 tin)**

#### 3.3.3. Lương theo ngành và theo kinh nghiệm

Ngành nói rất ít về lương (Hình 3.d). Trung vị lương của các ngành chỉ trải từ 11 triệu (nhóm
nghề khác) đến 17 triệu (công nghệ thông tin), và hộp tứ phân vị của các ngành chồng lên nhau gần
hết. Phân rã phương sai của log-lương theo 16 ngành cho eta² = 0,032, tức ngành chỉ giải thích
3,2 % biến thiên của lương.

![](../docs/figures/eda/eda-v3-03-luong-theo-nganh.png)
**Hình 3.d: Lương theo ngành (30.279 tin; hộp là khoảng tứ phân vị, vạch giữa là trung vị, không vẽ điểm ngoại lai)**

Kinh nghiệm nói nhiều hơn (Hình 3.e). Trung vị lương tăng đều theo số năm kinh nghiệm yêu cầu, từ
11 triệu ở tin không yêu cầu kinh nghiệm lên 25 triệu ở tin yêu cầu trên 3 năm. Sáu nhóm kinh
nghiệm giải thích 19,9 % biến thiên của log-lương, gấp khoảng sáu lần ngành; hệ số tương quan hạng
Spearman giữa số tháng kinh nghiệm và lương là 0,45.

![](../docs/figures/eda/eda-v3-04-luong-theo-kinh-nghiem.png)
**Hình 3.e: Lương theo kinh nghiệm yêu cầu (30.279 tin)**

Hệ quả: thông tin quyết định lương nằm rải trong văn bản, nhất là ở trường kinh nghiệm, chứ không
nằm ở nhãn ngành. Mô hình lương vì vậy đọc toàn bộ chuỗi 11 cột, trong đó có trường kinh nghiệm
(Bảng 3.1), thay vì chỉ dựa vào ngành.

#### 3.3.4. Tỷ lệ công bố lương

(Giữ nguyên chữ của 3.3.3 hiện tại; Hình 3.1 → Hình 3.f.)

#### 3.3.5. Độ dài văn bản và tỷ lệ bị cắt theo từng bộ mã hóa

(Giữ nguyên chữ của 3.3.4 hiện tại.)

#### 3.3.6. Từ đặc trưng của tiêu đề theo ngành

Mục này hỏi: chỉ nhìn tiêu đề thì các ngành có tách được nhau không. Với mỗi từ trong tiêu đề
(sau khi tách từ), đề tài lấy tỷ lệ tin của một ngành có từ đó, trừ đi tỷ lệ ấy ở các ngành còn
lại. Từ có hiệu số lớn là từ đặc trưng của ngành. Bảng 3.b liệt kê ba từ đặc trưng nhất của mỗi
ngành, chỉ tính các từ xuất hiện trong ít nhất 20 tiêu đề của ngành.

**Bảng 3.b: Ba từ đặc trưng nhất trong tiêu đề của mỗi ngành (30.279 tin; trong ngoặc: % tiêu đề của ngành có từ đó / % ở các ngành khác)**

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
| Công nghệ thông tin | thiết kế (15 / 5), nhà, trong "nhà phát triển", "nhà phân tích" (9 / 0), phần mềm (8 / 0) |
| Logistics – vận tải | nhân viên (62 / 44), mua (17 / 0), hàng (17 / 3) |
| Kinh doanh – bán hàng | kinh doanh (25 / 6), nhân viên (55 / 42), khách hàng (13 / 1) |
| Du lịch – nhà hàng | nhân viên (60 / 43), bán (8 / 2), cửa hàng (5 / 0) |
| Sản xuất – lao động phổ thông | nhân viên (56 / 43), kỹ thuật (12 / 3), sản xuất (7 / 0) |
| Nhóm nghề khác | nhân viên (47 / 44); không từ nào khác đủ 20 tiêu đề |

Nhiều ngành có từ riêng rất rõ: 69 % tiêu đề ngành kế toán chứa chữ "kế toán", trong khi ở các
ngành khác chỉ 1 %. Ngược lại, bốn ngành lớn là du lịch, kinh doanh, sản xuất và logistics có từ
dẫn đầu hoặc gần đầu là "nhân viên", một từ có mặt trong hơn 40 % tiêu đề của các ngành khác. Từ
riêng của du lịch – nhà hàng lại là "bán" và "cửa hàng", vốn là từ của bán hàng. Ngành công nghệ
thông tin có từ dẫn đầu là "thiết kế", cũng là từ dẫn đầu của ngành thiết kế – nghệ thuật. Nhóm
nghề khác không có từ riêng nào.

Hệ quả: với các ngành lớn và gần nhau, tiêu đề một mình không đủ để phân biệt. Du lịch, kinh
doanh và sản xuất cũng là ba ngành của các cặp mà mô hình chốt nhầm nhiều nhất trên dev (mục 4.8.1). Mô hình vì vậy đọc cả mô tả, yêu cầu và tám
trường phụ, không chỉ tiêu đề.

> **Nguồn số liệu:** `artifacts/eda/eda-v3.json` (`scripts/eda_v3.py`): `classes`, `salary`
> (`mean`, `std`, `min`, `p25`, `p50`, `p75`, `p90`, `p99`, `max`, `skew`, `skew_log1p`),
> `salary_by_category`, `variance.eta_squared_log` = 0,0320, `salary_by_experience`
> (`eta_squared_log` = 0,1993, `spearman_rho` = 0,4505, sáu nhóm), `title_keywords`.
> 93,0 %: `artifacts/eda/ch1-v3.json` (`salary_is_range_share`). Mốc đoán lớp lớn nhất:
> `artifacts/eda/floors-sal17-11c.json`. "nhà phát triển", "nhà phân tích": tra tay tiêu đề ngành
> công nghệ thông tin, 2026-12-07. Hình: `docs/figures/eda/eda-v3-01…04*.png`, cùng một lần chạy
> với các số trên.
