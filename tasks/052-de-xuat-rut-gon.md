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
- Trang 38 và 42: xem mục dưới (đo lại sau khi ghi A, C, D).

## Trang in 38 (trống 19 %, mục 4.4.2–4.4.4)

Bảng 4.6 (tên bảng, dòng tiêu đề hai dòng chữ và 5 dòng số) bị đẩy sang trang 39. Muốn bảng lên trang 38 thì chữ ở trang 38 phải ngắn đi khoảng 1–2 dòng. Hai đoạn "CafeBERT có MAE thấp nhất…" và "Với CafeBERT, một mô hình đa nhiệm…" đều dài 2 dòng; rút xuống 1 dòng thì phải bỏ số, nên không đề xuất.

### E — đoạn đầu 4.4.4 (4 dòng → 3, sát giới hạn)

Cũ:
> Khi cắt bỏ phần vượt độ dài tối đa, PhoBERT mất 21,6 % số token của train, các bộ mã hóa 512 token mất khoảng 5 %, BamiBERT mất 0,10 % (Bảng 3.5). Cắt đoạn chia tin dài thành nhiều đoạn, nên không mất token nào. Bảng 4.6 so hai cách trên các mô hình đơn nhiệm.

Mới:
> Cắt bỏ phần vượt độ dài tối đa làm PhoBERT mất 21,6 % số token train, các bộ mã hóa 512 token mất khoảng 5 %, BamiBERT mất 0,10 % (Bảng 3.5). Cắt đoạn (mục 2.1.4) không mất token nào. Bảng 4.6 so hai cách trên các mô hình đơn nhiệm.

Câu giải thích "chia tin dài thành nhiều đoạn" được thay bằng tham chiếu mục 2.1.4, nơi cắt đoạn đã được định nghĩa.

### G — bố cục, không đổi chữ (tùy chọn nếu E chưa đủ)

Sau Bảng 4.4 và Bảng 4.5 có một dòng trống, mỗi dòng cao bằng một dòng chữ. Đặt cỡ chữ của hai dòng trống này còn 6 pt thì tiết kiệm khoảng 1 dòng. Đổi lại, khoảng cách sau hai bảng này sẽ hẹp hơn sau các bảng khác.

## Trang in 42 (trống 14 %, mục 4.7.3–4.7.4)

Sau đoạn mở đầu 4.7.4 còn trống khoảng 4 dòng, nhưng đoạn "Tin thứ nhất…" (5 dòng) bị đẩy trọn sang trang 43. Rút một đoạn trên trang 42 đi một dòng thì đoạn này có thêm chỗ để tách, phần đầu ở lại trang 42. Đoạn "Luôn đoán lớp lớn nhất…" dài 3 dòng, rút xuống 2 thì phải bỏ số, nên không đề xuất.

### F — đoạn mở đầu 4.7.4 (3 dòng → 2)

Cũ:
> Mục này lấy ba tin của dev để xem mô hình chốt làm việc trên từng tin. Ba tin ứng với ba tình huống: đoán đúng cả ngành và lương, đoán sai ngành, và đoán sai lương nhiều.

Mới:
> Mục này xem mô hình chốt làm việc trên ba tin của dev, ứng với ba tình huống: đoán đúng cả ngành và lương, đoán sai ngành, và đoán sai lương nhiều.
