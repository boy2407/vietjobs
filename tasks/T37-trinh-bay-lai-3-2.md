# T37 — Trình bày lại mục 3.2 Tiền xử lý dữ liệu

**Mục tiêu.** Mục 3.2 trên Doc kể các bước hai lần: Bảng 3.2 liệt kê năm bước, rồi 3.2.1–3.2.5
đi lại từng bước; trong 3.2.4 lại có Bảng 3.5 bảy bước. Tác giả chọn (2026-12-07) bố cục "gom
theo mục đích": bỏ Bảng 3.2, ba tiểu mục, số tin còn lại nằm ngay trong câu, mỗi bước kể một lần,
không chữ dẫn in đậm.

## Việc

- [x] Viết nháp (dưới đây), giữ nguyên mọi con số của bản Doc hiện tại.
- [x] Tác giả duyệt nháp (2026-12-07).
- [x] Ghi lên Doc: sao lưu, thay thân 3.2, tiêu đề con và mục lục, đánh số lại bảng và dẫn chiếu.
- [x] Đọc lại Doc (API) và PDF (trang 19–21 của bản xuất).
- [ ] Tác giả cập nhật mục lục và danh mục bảng tự động trên Doc (nút làm mới trong giao diện).
- [x] Đồng bộ `docs/bao-cao/04-chuong-3-phuong-phap.md` (Rule 15): chép lại cả Chương 3 từ Doc.

## Thay đổi so với bản Doc

- Bỏ Bảng 3.2 (năm bước). Bảng 3.3–3.10 lùi một số: 3.3→3.2, 3.4→3.3, 3.5→3.4, 3.6→3.5,
  3.7→3.6, 3.8→3.7, 3.9→3.8, 3.10→3.9. Mọi chỗ "Bảng 3.x" trong Doc (kể cả mục 3.4 và 4.6) sửa theo.
- Bảng sửa nhãn lương bỏ dòng "Phân bố lệch phải nặng → log1p": đó không phải sửa lỗi nhãn, và
  đã nói ở mục 2.3.2. Còn ba dòng.
- Tiểu mục: 3.2.1 + 3.2.2 cũ → 3.2.1 mới; 3.2.3 + 3.2.4 cũ → 3.2.2 mới; 3.2.5 cũ → 3.2.3 mới.
  Dẫn chiếu "mục 3.2.x" trong Doc sửa theo bản đồ này.

---

## 3.2. Tiền xử lý dữ liệu

Từ tệp gốc 48.092 tin, dữ liệu được làm sạch còn 30.279 tin, gọi là bộ dữ liệu v3. Sau đó văn
bản của mỗi tin được đưa về dạng mà bộ mã hóa đọc, và bộ dữ liệu được chia thành ba tập. Mọi mô
hình ở Chương 4 dùng bộ dữ liệu này.

### 3.2.1. Làm sạch dòng và nhãn

Ba bước bỏ dòng chạy theo thứ tự dưới đây; nhãn lương được sửa xen giữa, không bỏ dòng nào.

Bước đầu tiên xóa các dòng giống nhau trên cả 18 cột. Hai dòng như vậy không thêm thông tin, chúng
là lỗi nhập liệu. Để lại, cùng một tin có thể rơi vào cả train và test, và điểm trên test không còn
đo khả năng tổng quát. Bước này xóa 385 dòng, còn 47.707 dòng.

Nhãn lương được sửa bằng ba phép, mỗi phép ứng với một dạng lỗi có thật trong dữ liệu (Bảng 3.2).
Phần đuôi phải được giữ lại. Trên 30.279 tin v3, 1.948 tin nằm trên hàng rào IQR 28 triệu. Ở hai
biên có 13 tin trên 200 triệu và 115 tin dưới 2 triệu, nghi nhập sai đơn vị; các tin này không bị
sửa. Cái đuôi được xử lý trong hàm mất mát (mục 2.3.2).

**Bảng 3.2: Ba phép sửa nhãn lương**

| Hiện tượng | Cách sửa |
|---|---|
| salary_min > salary_max | Hoán đổi hai biên |
| Chỉ công bố một biên | Dùng biên có thật cho cả hai |
| Không công bố con số nào | salary_disclosed = 0, không dùng làm nhãn lương |

Bước thứ hai bỏ các tin xung đột nhãn: những tin giống hệt một tin khác trên cả 17 cột không phải
nhãn nhưng mang nhãn ngành khác. Cùng một nội dung với hai đáp án là nhiễu chắc chắn, mô hình không
thể học đúng cả hai. Cả nhóm bị bỏ, không giữ bản nào, vì không có căn cứ để biết nhãn nào đúng.
Bước này bỏ 5.220 tin, còn 42.487 tin.

Bước này chỉ bỏ những tin trùng trên toàn bộ 17 cột, nên nhãn mâu thuẫn ở mức lỏng hơn vẫn còn.
Trong train, 3.665 nhóm tin có cùng tiêu đề, mô tả và yêu cầu nhưng mang nhiều nhãn, gồm 8.316 tin.
Đề tài đặt một quy tắc cho các xung đột còn lại: không gán lại nhãn. Mọi nhãn được giữ như người
đăng tin đã chọn, để mọi cải thiện đến từ mô hình chứ không từ việc sửa dữ liệu. Các xung đột tập
trung ở một số cặp lớp; Bảng 3.3 liệt kê năm cặp có nhiều nhóm tin mâu thuẫn nhất trong train. Đề
tài thử bốn cách xử lý các xung đột này mà không sửa nhãn (mục 2.3.1); kết quả ở mục 4.6.

**Bảng 3.3: Năm cặp lớp có nhiều nhóm tin mâu thuẫn nhất trong train**

| Lớp A | Lớp B | Nhóm tin trong train mang cả hai nhãn |
|---|---|---|
| Du lịch – nhà hàng | Kinh doanh – bán hàng | 414 |
| Du lịch – nhà hàng | Sản xuất – lao động phổ thông | 304 |
| Marketing – truyền thông | Thiết kế – nghệ thuật | 294 |
| Kinh doanh – bán hàng | Sản xuất – lao động phổ thông | 281 |
| Kinh doanh – bán hàng | Marketing – truyền thông | 251 |

Bước thứ ba chỉ giữ tin có công bố lương. Tin không công bố không có nhãn cho bài toán lương (mục
3.3.3). Giữ chung một tập tin cho cả hai bài toán thì hai bài toán học và được chấm trên đúng cùng
dữ liệu, và mô hình đa nhiệm (mục 2.2.3) không phải bỏ trống nhãn lương ở một phần dữ liệu. Bước
này bỏ 12.208 tin, còn 30.279 tin, cả 16 nhóm ngành đều có mặt.

### 3.2.2. Chuẩn bị văn bản đầu vào

Các bộ mã hóa tách văn bản thành đơn vị con rồi tra trong bảng nhúng đã học từ kho văn bản đã chuẩn
hóa. Văn bản lệch khỏi dạng đó không gây lỗi, nó chỉ vỡ thành những mảnh hiếm và cho vectơ kém hơn.
Các bước ở Bảng 3.4 đưa văn bản về đúng dạng mà bộ mã hóa đã học, theo đúng thứ tự trong bảng.
Không bước nào bỏ dòng.

**Bảng 3.4: Các bước xử lý văn bản trước khi vào bộ mã hóa**

| | Bước | Ví dụ | Áp dụng cho |
|---|---|---|---|
| 1 | Chuẩn hóa Unicode NFC, bỏ ký tự điều khiển, gộp khoảng trắng | e + hai dấu tổ hợp → ế | Mọi bộ mã hóa |
| 2 | Chuẩn hóa vị trí dấu thanh | hòa = hoà; thúy = thuý | Mọi bộ mã hóa |
| 3 | Mở rộng từ viết tắt | NV → nhân viên; BHXH → bảo hiểm xã hội | Mọi bộ mã hóa |
| 4 | Che con số lương | 18 triệu → <SALARY> | Mọi bộ mã hóa, cả hai bài toán |
| 5 | Tách từ (underthesea) | nhân viên → nhân_viên | Chỉ PhoBERT |
| 6 | Ghép 11 cột: tiêu đề . mô tả . yêu cầu, rồi tám trường phụ có nhãn, phúc lợi đứng cuối | … yêu cầu . Địa điểm: … . Phúc lợi: … | Mọi bộ mã hóa |
| 7 | Tách đơn vị con, chia đoạn theo độ dài tối đa | — | 256 token (PhoBERT), 512 (CafeBERT, XLM-R, ViSoBERT), 1024 (BamiBERT) |

Thứ tự này là bắt buộc. Che lương chạy sau mở rộng viết tắt, vì "8tr" phải thành một con số trước
khi che được. Che lương chạy trước tách từ, vì ký hiệu <SALARY> không được bị tách. Bước 2 và bước
3 chỉ áp cho ba trường chính; tám trường phụ đều được che lương ở bước 4. Ba trường chính giữ nguyên
chữ hoa, vì các bộ tách token phân biệt hoa thường; các trường dạng danh sách (bằng cấp, kỹ năng kỹ
thuật, phúc lợi) được đưa về chữ thường khi trải phẳng. Chỉ PhoBERT được tách từ, vì PhoBERT học
trên văn bản đã tách từ, còn bốn bộ mã hóa kia học trên văn bản chưa tách (mục 2.1). Tiêu đề đứng
đầu chuỗi và phúc lợi đứng cuối, để phần nhận dạng nghề luôn nằm ở đoạn đầu. Bước 7 được mô tả ở
mục 3.4.1.

Bước 4 là cơ chế chống rò rỉ dữ liệu. Rò rỉ dữ liệu là khi mô hình nhìn thấy thông tin mà lúc dự
đoán thật nó không có. Với bài toán lương, đường rò rỉ là chính con số lương được nhắc lại trong văn
bản tin đăng. Lỗi này không sinh ra thông báo nào, nó chỉ tạo ra một điểm số đẹp không có giá trị.

Mỗi cột văn bản vì vậy có thêm một bản đã che (masked), trong đó mọi con số lương được thay bằng ký
hiệu <SALARY>. Hàm features.resolve_column là nơi duy nhất quyết định bài toán nào đọc bản nào. Trên
lược đồ v3, cả hai bài toán đọc cùng chuỗi đã che, và tám trường phụ cũng được che trước khi nối vào
chuỗi đầu vào. Cột phúc lợi là cột nhắc lại con số lương nhiều nhất, ở 10,65 % số dòng của tệp gốc
(47.707 tin). Ràng buộc này được giữ bằng hai bộ kiểm thử tự động, tests/test_no_leak.py và
tests/test_dl_text.py. Sau khi che, kiểm tra lại 11 cột bằng biểu thức chính quy cho 0 tin còn con
số kèm đồng hoặc USD.

Phép kiểm tra này chưa phủ hết các cách viết lương, và đây là một hạn chế của đề tài. Hàm che nhận ra
con số đi kèm đơn vị đồng, triệu hoặc USD. Hàm bỏ sót hai dạng: số tách hàng nghìn không ghi đơn vị
(ví dụ 8.000.000) và số viết tắt bằng m hoặc k (ví dụ 12m). Khi đối chiếu văn bản đã che với nhãn
lương của chính tin đó, 188 trên 30.279 tin (0,62 %) vẫn còn thấy mức lương của mình: 127 tin ở
train, 25 ở dev, 36 ở test. Trên dev, bỏ 25 tin này ra thì MAE của mô hình chốt đổi từ 3,4804 thành
3,4878 triệu đồng. Ảnh hưởng của 127 tin lộ trong train lên quá trình học chưa được đo. Tập ngoài
ext37k được che bằng một hàm chặt hơn, chỉ 1 trên 6.161 tin còn thấy mức lương của mình.

### 3.2.3. Phân chia tập dữ liệu

(Giữ nguyên chữ của 3.2.5 hiện tại; Bảng 3.6 → Bảng 3.5, Bảng 3.7 → Bảng 3.6.)

---

> **Nguồn số liệu:** không có số mới. Mọi con số chép từ bản Doc hiện tại của mục 3.1–3.2 (đọc
> 2026-12-07); bản nháp chỉ sắp xếp lại, không đo lại.

## Thứ tự cuối cùng trên Doc

Khi ghi, một số đoạn giữ vị trí đoạn cũ trên Doc nên thứ tự hơi khác nháp:

- 3.2.1: câu "Nhãn lương được sửa bằng ba phép…" → Bảng 3.2 → đoạn phần đuôi (kết bằng "mục 2.3.2").
- "Đề tài đặt một quy tắc…" là một đoạn riêng; câu dẫn Bảng 3.3 đứng trước bảng.
- "Đề tài thử bốn cách…" đứng sau Bảng 3.3, rồi đến "Bước thứ ba…".
- 3.2.2: Bảng 3.4 → "Thứ tự này là bắt buộc…" → ba đoạn chống rò rỉ (mở bằng "Bước 4 là cơ chế chống rò rỉ dữ liệu.").
- 3.2.3 giữ nguyên chữ; bảng thành Bảng 3.5, 3.6.

Sao lưu trước khi ghi: Doc `1I2c-7fUTR7rfZhuvArW15dTsFu8lpY2q2vZqjmSmAHA`.

## Nhật ký

- 2026-12-07 — Tạo task, viết nháp (Claude, main session).
- 2026-12-07 — Tác giả duyệt; ghi lên Doc (sao lưu ở trên), đánh số lại Bảng 3.3–3.10 → 3.2–3.9, dẫn chiếu mục 3.2.x, ba dòng mục lục. Đọc lại qua API và PDF: đúng bố cục. Còn đồng bộ chương 3 trong repo.
- 2026-12-07 — Rule 15: chương 3 repo trước đó còn bố cục cũ (3.1–3.5, Bộ dữ liệu VietJobs), nên chép lại cả chương từ Doc (3.1–3.4), thêm khối nguồn số liệu lấy từ T29 và hình eda-06 cho Hình 3.1. Đối chiếu từng dòng chữ repo với Doc: 141/141 dòng khớp. Bảng điều khiển ghi "khớp Doc". Chương 4 và 6 trong repo còn dẫn số mục cũ của chương 3 (§3.5, §3.7, Bảng 3.6…); chưa sửa vì đó là nháp chương 4 cũ.
- 2026-12-07 — Phát hiện trên Doc: mục 3.4.1 còn câu "Mô hình học bằng hàm mất mát (2.1)" nhưng công thức (2.1) đã bỏ ở T36; chờ tác giả quyết.
- 2026-12-07 — Tác giả chốt bỏ tên "v3"/"lược đồ v3" khỏi báo cáo: thay 14 chỗ trên Doc (2.3.2, 3.1, 3.2, 3.2.1, 3.2.2, Bảng 3.6–3.8, 3.3, 3.3.2–3.3.4, 3.4.3) bằng "bộ dữ liệu đã làm sạch" hoặc bỏ định danh. Sao lưu Doc trước khi ghi: `12anj6Kt7zd-ekAC_aObHczf6aMr6wadIo4feV8H6DSo`. Đọc lại: Doc không còn "v3" ngoài tên mô hình Llama-SEA-LION-v3-8B. Chương 3 repo sửa theo; chương 2 repo sửa câu 2.3.2 nhưng chưa commit (lẫn thay đổi cũ của T25). Thêm quy ước vào `quy-uoc-viet.md`.
