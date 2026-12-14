# Đề xuất rút gọn chữ để lấp trang trống — 2026-12-14

Đo trong trình soạn Google Docs (76 trang). Mỗi đề xuất giữ đủ mọi ý, mọi con số và mọi tham chiếu. Chưa ghi gì vào Doc hay repo.

## Cụm trang in 35–37 (mục 4.2)

Trang 35 trống 35 % vì Hình 4.1 (cao 281 pt) không vừa. Trang 36 trống 18 % vì Hình 4.2 (cao 449 pt) không vừa.

Muốn Hình 4.1 lên trang 35 thì phần chữ ở trang 34–35 phải ngắn đi khoảng 4–5 dòng. Khi đó trang 36 còn khoảng 420–450 pt. Thu Hình 4.2 còn 85 % (cao 382 pt) thì hình vừa trang này. Nếu không thu, Hình 4.2 lại bị đẩy xuống và trang 36 trống hơn nửa trang (đã thử).

Bốn đoạn A–D đều ở mục 4.2.1–4.2.2.

### A — đoạn đầu 4.2.1 (khoảng 4 dòng → 3)

Cũ:
> Đầu Dense nhận một vectơ duy nhất cho mỗi tin. Vectơ này là trung bình vectơ của mọi token trong mọi đoạn của tin (mục 2.1.4). Vectơ có 1.024 chiều với CafeBERT và 768 chiều với bốn bộ mã hóa còn lại. Trước khi vào mạng, mỗi chiều được chuẩn hóa về trung bình 0 và độ lệch chuẩn 1; trung bình và độ lệch chuẩn tính trên train.

Mới:
> Đầu Dense nhận một vectơ cho mỗi tin: trung bình vectơ của mọi token trong mọi đoạn (mục 2.1.4), có 1.024 chiều với CafeBERT và 768 chiều với bốn bộ mã hóa còn lại. Trước khi vào mạng, mỗi chiều được chuẩn hóa về trung bình 0 và độ lệch chuẩn 1, tính trên train.

### B — danh sách bốn lớp của đầu Dense (5 dòng → 3), đổi danh sách thành một câu

Cũ:
> Đầu Dense đơn nhiệm gồm bốn lớp, theo thứ tự (Hình 4.1a):
> 1. LayerNorm trên vectơ đầu vào;
> 2. lớp kết nối đầy đủ 256 nơ-ron, hàm kích hoạt GELU, dropout 0,3;
> 3. lớp kết nối đầy đủ 128 nơ-ron, GELU, dropout 0,3;
> 4. lớp ra: 16 giá trị cho ngành, hoặc một giá trị là log1p của lương.

Mới:
> Đầu Dense đơn nhiệm gồm bốn lớp theo thứ tự (Hình 4.1a): LayerNorm trên vectơ đầu vào; lớp kết nối đầy đủ 256 nơ-ron, hàm kích hoạt GELU, dropout 0,3; lớp kết nối đầy đủ 128 nơ-ron, GELU, dropout 0,3; và lớp ra gồm 16 giá trị cho ngành, hoặc một giá trị là log1p của lương.

Danh sách năm bước của đầu RNN ở 4.2.2 vẫn giữ dạng danh sách. Hai mục vì vậy sẽ trình bày khác nhau. Nếu muốn hai mục giống nhau thì bỏ B; khi đó trang 35 chỉ ngắn đi khoảng 3 dòng, có thể chưa đủ cho Hình 4.1.

### C — đoạn cuối 4.2.1 (3 dòng → 2)

Cũ:
> Bộ mã hóa không được huấn luyện, nên chỉ các lớp này được cập nhật. Với CafeBERT, đầu phân loại có 299.408 tham số và đầu lương có 297.473 tham số. Mỗi cấu hình chạy 5 lần, huấn luyện trên CPU.

Mới:
> Bộ mã hóa không được huấn luyện, nên chỉ các lớp này được cập nhật: với CafeBERT, đầu phân loại có 299.408 tham số, đầu lương 297.473. Mỗi cấu hình chạy 5 lần trên CPU.

### D — đoạn đầu 4.2.2 (3 dòng → 2–3)

Cũ:
> Đầu RNN không đọc một vectơ trung bình mà đọc cả dãy vectơ token. Các đoạn của một tin được nối lại theo đúng thứ tự thành một dãy (mục 2.1.4). Dãy đi qua năm bước, vẽ trong khung "thân RNN dùng chung" và hai đầu ra của Hình 4.2:

Mới:
> Đầu RNN đọc cả dãy vectơ token thay vì một vectơ trung bình. Các đoạn của tin được nối theo đúng thứ tự thành một dãy (mục 2.1.4), rồi đi qua năm bước, vẽ trong khung "thân RNN dùng chung" và hai đầu ra của Hình 4.2:

### Kèm theo (bố cục, không đổi chữ)

Thu Hình 4.2 còn 85 % (330 × 449 pt → 281 × 382 pt).

## Các trang khác

- Trang 21–22 (11 %, 21 %): Hình 3.1 cao 344 pt. Muốn hình lên trang 22 phải cắt khoảng 8–12 dòng ở mục 3.3.1, nhiều quá. Đề xuất để nguyên.
- Trang 25 (15 %): trang chỉ có Hình 3.2 và 3.3, không có chữ để rút. Đề xuất để nguyên.
- Trang 38 (19 %) và 42 (14 %): sẽ xê dịch sau khi sửa cụm 35–37. Đo lại rồi mới soạn đề xuất.
