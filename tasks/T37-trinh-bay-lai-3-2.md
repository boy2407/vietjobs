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
- 2026-12-07: tác giả duyệt cả hai sửa ở 3.2.1. Sao lưu trước khi ghi: `18JlxDZj7_2CMmzn2PLpWX0GJrLkKXQ0HTunaYacyoPo`. Bảng 3.2 (ba phép sửa nhãn lương) thay bằng một câu về trung điểm và 47 tin chỉ ghi một mức (45 + 2; 0 tin có min > max nên bỏ dòng hoán đổi). Các đoạn nhóm tin mâu thuẫn và Bảng 3.3 thay bằng đoạn Nháp 4 (mở câu bằng "Bước này" thay "Bước thứ hai" vì đoạn trước đã nói bước thứ hai). Bảng 3.4–3.10 đổi thành 3.2–3.8 (replaceAllText 3+2+2+3+5+3+1 chỗ). Repo chép lại, so 131/131 dòng khớp Doc. Mục 4.8.1 (Nháp 4) chờ ráp Chương 4.

## Nháp 2 — đoạn nhóm tin mâu thuẫn và Bảng 3.3 (2026-12-07)

Tác giả: câu "3.665 nhóm tin có cùng tiêu đề, mô tả và yêu cầu" đếm trên 3 cột, trong khi mô hình
đọc 11 cột; đoạn và bảng thiếu câu dẫn và câu kết. Đếm lại trên chuỗi 11 cột mà mô hình chốt đọc
(`scripts/xung_dot_11c.py`, chạy trên train 21.801 tin ở trnghia-macbook →
`artifacts/eda/xung-dot-11c.json`). Kiểm tra chéo: khóa 3 cột chưa tách từ cho 3.624 nhóm / 8.208
tin, khớp `t24-conflict-groups.json` (`unsegmented`).

Thay bốn đoạn từ "Bước này chỉ bỏ những tin trùng…" đến "…trình bày ở mục 4.6." bằng:

Bước thứ hai chỉ bỏ những tin giống nhau trên cả 17 cột. Vẫn còn những tin giống hệt nhau ở phần
mô hình đọc, tức chuỗi 11 cột đầu vào (Bảng 3.1), nhưng mang nhãn ngành khác nhau; chúng chỉ khác
nhau ở phần mô hình không thấy. Đề tài gọi mỗi cụm tin như vậy là một nhóm tin mâu thuẫn: với mô
hình, đó là cùng một đầu vào nhưng có hai hoặc nhiều đáp án. Trong train còn 507 nhóm tin mâu
thuẫn, gồm 1.034 tin, tức 4,7 % số tin train.

Đề tài không gán lại nhãn cho các nhóm này. Mọi nhãn được giữ như người đăng tin đã chọn, để mọi
cải thiện đến từ mô hình chứ không từ việc sửa dữ liệu. Các nhóm tin mâu thuẫn vì vậy vẫn nằm
trong tập huấn luyện.

Các nhóm tin mâu thuẫn không rải đều trên 16 ngành mà dồn vào một số cặp ngành. Bảng 3.3 liệt kê
năm cặp có nhiều nhóm nhất. Mỗi dòng cho biết có bao nhiêu nhóm tin trong train mà trong cùng
một nhóm vừa có tin mang nhãn ngành A, vừa có tin mang nhãn ngành B.

**Bảng 3.3: Năm cặp ngành có nhiều nhóm tin mâu thuẫn nhất (train, 21.801 tin)**

| Ngành A | Ngành B | Số nhóm tin mâu thuẫn giữa A và B |
|---|---|---|
| Du lịch – nhà hàng | Kinh doanh – bán hàng | 60 |
| Du lịch – nhà hàng | Sản xuất – lao động phổ thông | 47 |
| Marketing – truyền thông | Thiết kế – nghệ thuật | 32 |
| Kinh doanh – bán hàng | Marketing – truyền thông | 31 |
| Kinh doanh – bán hàng | Sản xuất – lao động phổ thông | 26 |

Trong một nhóm tin mâu thuẫn, mô hình chỉ có thể đoán đúng một trong các nhãn, nên các nhóm này
là phần nhiễu mà mô hình không học hết được. Đề tài thử bốn cách giảm ảnh hưởng của chúng mà không
sửa nhãn (mục 2.3.1); kết quả và lý do không chọn được trình bày ở mục 4.6.

> **Nguồn số liệu:** `artifacts/eda/xung-dot-11c.json` (`11_cot_dau_vao`: `groups_multi_label` =
> 507, `rows_in_multi_label_groups` = 1.034, `top5_pairs`; `n_rows` = 21.801). 4,7 % = 1.034 / 21.801.

## Nháp 3 — nhóm tin mâu thuẫn đo ở ba mức (2026-12-07)

Thay Nháp 2. Tác giả muốn kể theo mạch: bước hai so 17 cột → mô hình đọc 11 cột và vẫn gặp
mâu thuẫn → đo riêng ba trường chính thì thấy gì → kết luận vì sao vẫn giữ để huấn luyện. Viết
gọn, không tách riêng 76 nhóm giống hệt nhau trên mọi cột (đã nằm trong 507). Số ba trường chính
dùng bản chưa tách từ (3.624 / 8.208) cho cùng cách đếm với 11 cột; số cũ 3.665 / 8.316 là bản
đã tách từ.

Thay các đoạn từ "Bước này chỉ bỏ những tin trùng…" đến "…trình bày ở mục 4.6." bằng:

Bước thứ hai so trên cả 17 cột, nên chỉ bắt được những tin giống nhau hoàn toàn. Mô hình lại
không đọc 17 cột mà đọc chuỗi 11 cột (Bảng 3.1). Vì vậy đề tài đo lại trên train (21.801 tin) ở
hai mức: chuỗi 11 cột mà mô hình đọc, và riêng ba trường chính là tiêu đề, mô tả, yêu cầu. Ở mỗi
mức, một nhóm tin mâu thuẫn là một cụm tin giống hệt nhau ở mức đó nhưng mang từ hai nhãn ngành
trở lên. Ví dụ, hai tin "Chuyên Viên Tư Vấn Tuyển Sinh" có cùng chuỗi đầu vào, một tin mang nhãn
giáo dục – đào tạo, tin kia mang nhãn kinh doanh – bán hàng. Bảng 3.3 cho kết quả ở hai mức.

**Bảng 3.3: Nhóm tin mâu thuẫn trong train ở hai mức so sánh (21.801 tin)**

| Ngành A | Ngành B | Số nhóm, so trên 11 cột | Số nhóm, so trên ba trường chính |
|---|---|---|---|
| Du lịch – nhà hàng | Kinh doanh – bán hàng | 60 | 409 |
| Du lịch – nhà hàng | Sản xuất – lao động phổ thông | 47 | 300 |
| Marketing – truyền thông | Thiết kế – nghệ thuật | 32 | 285 |
| Kinh doanh – bán hàng | Marketing – truyền thông | 31 | 248 |
| Kinh doanh – bán hàng | Sản xuất – lao động phổ thông | 26 | 279 |
| Mọi cặp ngành | | 507 nhóm, 1.034 tin (4,7 %) | 3.624 nhóm, 8.208 tin (37,6 %) |

Hai mức cho hai kết quả. Thứ nhất, nếu chỉ nhìn ba trường chính thì 37,6 % số tin train nằm
trong nhóm mâu thuẫn. Khi ghép thêm tám trường phụ, chỉ còn 4,7 %: 3.117 nhóm đã có đầu vào khác
nhau. Phần lớn các nhóm còn lại chỉ khác nhau ở những cột mô hình không đọc, chủ yếu là kỹ năng
mềm. Thứ hai, ở cả hai mức, mâu thuẫn dồn vào cùng năm cặp ngành.

Đề tài giữ cả 1.034 tin này trong tập huấn luyện, không bỏ và không gán lại nhãn, vì ba lý do.
Thứ nhất, như ví dụ tư vấn tuyển sinh, cả hai nhãn có thể cùng hợp lý, và không có căn cứ để biết
nhãn nào đúng. Thứ hai, khi các tin giống nhau cùng nằm trong train, hàm Cross-Entropy cộng trên
từng tin sẽ kéo dự đoán của mô hình về tỷ lệ các nhãn trong nhóm, nên mô hình học rằng tin đó
thuộc cả hai ngành thay vì học thuộc một nhãn. Thứ ba, các nhóm này chỉ chiếm 4,7 % train. Đổi
lại, trong mỗi nhóm mô hình chỉ đoán đúng được một nhãn, nên đây là phần lỗi mô hình không tránh
được. Đề tài thử bốn cách giảm ảnh hưởng của các nhóm này mà không sửa nhãn (mục 2.3.1); kết quả
và lý do không chọn được trình bày ở mục 4.6.

> **Nguồn số liệu:** `artifacts/eda/xung-dot-11c.json` (`11_cot_dau_vao`, `3_truong_chinh_raw`:
> `groups_multi_label`, `rows_in_multi_label_groups`, `top5_pairs`; `n_rows` = 21.801;
> `scripts/xung_dot_11c.py`). 37,6 % = 8.208 / 21.801; 4,7 % = 1.034 / 21.801; 3.117 = 3.624 − 507.
> "Chủ yếu là kỹ năng mềm": `groups_differing_by_column.soft_skills_text` = 404 trên 507 nhóm.
> Ví dụ "Chuyên Viên Tư Vấn Tuyển Sinh": tra tay trong train (dòng 7217 và 17463), 2026-12-07. Lý do thứ hai là đẳng thức của hàm mất
> mát (`research_notes/Nhãn mâu thuẫn tin đăng lại/methods.md` §1), không phải số đo.

## Nháp 4 — Chương 3 ngắn, phân tích chuyển sang mục 4.8.1 (2026-12-07)

Tác giả chọn: Chương 3 chỉ nói đã giữ gì và vì sao (trả lời câu hỏi của mục 3.2 "đã giữ, bỏ, sửa
và biến đổi những gì"); phần so sánh các mức và liên hệ với lỗi chuyển sang mục 4.8.1 Lỗi phân
loại (khung T25). Thay Nháp 2 và Nháp 3.

### Chương 3, mục 3.2.1

Thay các đoạn từ "Bước này chỉ bỏ những tin trùng…" đến "…trình bày ở mục 4.6.", kể cả Bảng 3.3,
bằng một đoạn. Bảng 3.4–3.9 lùi thành 3.3–3.8.

Bước thứ hai chỉ bỏ những tin giống nhau trên cả 17 cột. Trên chuỗi 11 cột mà mô hình đọc, train
vẫn còn 507 nhóm tin giống hệt nhau nhưng mang từ hai nhãn ngành trở lên, gồm 1.034 tin, tức 4,7 %
số tin train. Ví dụ, hai tin "Chuyên Viên Tư Vấn Tuyển Sinh" có cùng nội dung, một tin mang nhãn
giáo dục – đào tạo, tin kia mang nhãn kinh doanh – bán hàng. Đề tài giữ các tin này và không gán
lại nhãn, để mọi cải thiện đến từ mô hình chứ không từ việc sửa dữ liệu. Liên hệ giữa các nhóm này
và lỗi của mô hình được phân tích ở mục 4.8.1; bốn cách giảm ảnh hưởng của chúng mà không sửa nhãn
được thử ở mục 4.6.

### Chương 4, mục 4.8.1. Lỗi phân loại và nhóm tin mâu thuẫn

Mục 3.2.1 cho biết train còn 507 nhóm tin mâu thuẫn, tức những cụm tin có cùng chuỗi đầu vào 11
cột nhưng mang từ hai nhãn ngành trở lên. Mục này trả lời hai câu hỏi: mâu thuẫn ấy lớn đến đâu
nếu so ở mức ba trường chính, và nó có trùng với lỗi của mô hình chốt trên dev hay không.

Hai cột giữa của Bảng 4.x đếm nhóm tin trong train; cột cuối đếm tin dev mà mô hình chốt đoán
nhầm giữa hai ngành, ghi theo hai chiều.

**Bảng 4.x: Nhóm tin mâu thuẫn trong train và lỗi trên dev theo năm cặp ngành**

| Cặp ngành | Nhóm tin mâu thuẫn trong train, so 11 cột | Nhóm tin mâu thuẫn trong train, so ba trường chính | Tin dev bị đoán nhầm từ ngành này sang ngành kia (cả hai chiều) |
|---|---|---|---|
| Du lịch – nhà hàng và Kinh doanh – bán hàng | 60 | 409 | 105 (52 + 53) |
| Du lịch – nhà hàng và Sản xuất – lao động phổ thông | 47 | 300 | 38 (29 + 9) |
| Marketing – truyền thông và Thiết kế – nghệ thuật | 32 | 285 | 43 (29 + 14) |
| Kinh doanh – bán hàng và Marketing – truyền thông | 31 | 248 | 26 (19 + 7) |
| Kinh doanh – bán hàng và Sản xuất – lao động phổ thông | 26 | 279 | 44 (21 + 23) |
| Mọi cặp ngành | 507 nhóm, 1.034 tin | 3.624 nhóm, 8.208 tin | 781 lỗi trên 2.422 tin |

So ở mức ba trường chính (tiêu đề, mô tả, yêu cầu), 8.208 tin, tức 37,6 % train, nằm trong nhóm
mâu thuẫn. Khi ghép thêm tám trường phụ, chỉ còn 1.034 tin, tức 4,7 %: 3.117 nhóm đã có đầu vào
khác nhau. Phần lớn các nhóm còn lại chỉ khác nhau ở những cột mô hình không đọc, chủ yếu là kỹ
năng mềm. Ở cả hai mức, mâu thuẫn dồn vào cùng năm cặp ngành.

Trên dev, mô hình chốt sai 781 trên 2.422 tin. 256 lỗi, tức 32,8 %, là nhầm giữa hai ngành của
năm cặp trong Bảng 4.x. Mở rộng ra, 62 trên 120 cặp ngành có ít nhất một nhóm mâu thuẫn trong
train, và 733 lỗi, tức 93,9 %, rơi vào các cặp đó. Lỗi của mô hình vì vậy dồn vào đúng những cặp
ngành mà chính dữ liệu huấn luyện không phân biệt được. Phép đo này cho thấy hai hiện tượng đi
cùng nhau; nó không tách được phần lỗi do nhãn mâu thuẫn với phần lỗi do hai ngành vốn gần nhau.

Đề tài vẫn giữ các nhóm tin mâu thuẫn trong tập huấn luyện, vì ba lý do. Thứ nhất, như ví dụ tư
vấn tuyển sinh, cả hai nhãn có thể cùng hợp lý, và không có căn cứ để biết nhãn nào đúng. Thứ hai,
khi các tin giống nhau cùng nằm trong train, hàm Cross-Entropy cộng trên từng tin kéo dự đoán của
mô hình về tỷ lệ các nhãn trong nhóm, nên mô hình học rằng tin đó thuộc cả hai ngành thay vì học
thuộc một nhãn. Thứ ba, các nhóm này chỉ chiếm 4,7 % train. Đổi lại, trong mỗi nhóm mô hình chỉ
đoán đúng được một nhãn, nên đây là phần lỗi không tránh được.

> **Nguồn số liệu:** train: `artifacts/eda/xung-dot-11c.json` (`scripts/xung_dot_11c.py`). Dev:
> `artifacts/eda/loi-xung-dot-dev.json` (`scripts/loi_xung_dot_dev.py`, đọc
> `splits-sal17-11c/dev.csv` và `artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/predictions_dev.parquet`;
> thứ tự dòng đã kiểm khớp). 32,8 % = 256 / 781; 93,9 % = 733 / 781; 120 = số cặp của 16 ngành.
> Dev và train không chung chuỗi đầu vào nào (`dev_rows_key_in_train` = 0, do chia theo nhóm), nên
> phép đo chỉ nhìn theo cặp ngành. Không dùng test.
- 2026-12-07 — Nháp 4: tác giả hỏi cột "Lỗi trên dev giữa hai ngành"; đổi tên cột thành "Tin dev bị đoán nhầm từ ngành này sang ngành kia (cả hai chiều)", ghi hai chiều trong ngoặc, thêm câu dẫn trước bảng.
