# T36 — Viết lại mục hàm mất mát và xuất hình công thức

**Mục tiêu.** Viết lại §2.5 trong bản thảo Chương 2 theo yêu cầu diễn giải dễ hiểu; xuất công thức (2.2)–(2.9) thành tám PNG và một ZIP.

## Checklist

- [x] Đọc quy ước viết báo cáo và bản §2.5 hiện hành.
- [x] Viết lại §2.5, giữ nguyên các số liệu và bốn marker trích dẫn được yêu cầu.
- [x] Kết xuất tám PNG bằng matplotlib, mathtext STIX, nền trắng, 300 dpi.
- [x] Nén tám hình vào ZIP và kiểm tra ảnh xem trước.
- [x] Cập nhật phần thân mục 2.3 trong Google Doc bằng gws sau khi tác giả đăng nhập.

## Tiêu chí hoàn tất

Bản repo có mục 2.5 dễ đọc, đủ công thức và Bảng 2.2; tám ảnh PNG và ZIP sẵn sàng chèn vào Google Docs. Đồng bộ Google Doc là bước riêng, cần tác giả duyệt bản chữ trước.

## Nhật ký tiến độ

- 2026-12-07 — Viết lại §2.5 trong `docs/bao-cao/03-chuong-2-tong-quan.md`; tạo tám hình trong `docs/bao-cao/cong-thuc-2-5/` và ZIP đi kèm. Ảnh được xem lại; dấu tiếng Việt trong “nếu” hiển thị đúng bằng ký tự dấu kết hợp MathText. 2026-12-07 — Theo yêu cầu mới, cập nhật mục 2.3 trên Google Doc. Đã tạo phiên bản có tên “Trước khi sửa 2.5” qua giao diện như yêu cầu. Chuyển sang gws theo chỉ dẫn tác giả; `gws auth login` dừng vì chưa cấu hình OAuth client (cần `gws auth setup` hoặc `client_secret.json`). Chưa sửa nội dung Doc.

### 2026-12-07 — Yêu cầu mới: gộp mục 2.3 và 2.4

- [x] Chuẩn bị bản chữ theo đề bài mới: bốn tiểu mục, 12 công thức và Bảng 2.2; trả trong chat để tác giả duyệt.
- [x] Chạy Python tạo `outputs/muc-2-3/cong-thuc-2-2.png` đến `cong-thuc-2-13.png`, ZIP và ảnh tổng hợp.
- [ ] Đồng bộ bản được duyệt vào hai bản thảo; chưa báo đồng bộ.
- Đã thử đọc Doc bằng `gws docs documents get`: lỗi keyring không truy cập được thông tin đăng nhập, HTTP request failed. Không sửa Doc hoặc bản chương repo.
- Phạm vi so sánh: chưa đọc được revision hiện hành, chưa đối chiếu mục lục và §1.10; T36 tiếp tục doing.

### 2026-12-07 — Cập nhật hai bản theo yêu cầu mới

- Đã đọc Google Doc bằng gws sau đăng nhập; sao lưu `1Ybk45X8j3jSQ8-F27ep7pbFZUhPUACqUs-Mi0JIuh0U` trước khi ghi.
- Thay phần Doc §2.3–§2.4 bằng một mục mới, bốn tiểu mục; giữ mục đánh giá kế tiếp, danh sách tự đánh số cập nhật nó thành §2.4. Cập nhật các dòng mục lục liên quan và câu mô tả Chương 2 trong §1.10.
- Chèn đủ 12 ảnh PNG riêng tư qua Doc trung gian `1LKYuQYK7_kJVWrXmH8NlbajICuENL5LnyQAf39JIp2E`; không đổi quyền chia sẻ. Bảng 2.2 là bảng native 11 hàng × 4 cột.
- Bản repo cập nhật phần tương ứng §2.5, các PNG và ZIP tại `docs/bao-cao/cong-thuc-2-3/`. Các dẫn chiếu nội bộ dùng số mục thực tế của mỗi bản.
- Kiểm tra đọc lại: toàn bộ đoạn văn yêu cầu đã có, 12 ảnh, 44 ô bảng khớp; mục nhãn nhiễu cũ đã bỏ. Kiểm tra bản PDF trang 26–34: ảnh và dấu tiếng Việt hiển thị; đã sửa bảng sang trang mới với cỡ chữ 11 pt. Có một lượt ghi bị từ chối do revision thay đổi; đã đọc lại và giữ requiredRevisionId khi ghi tiếp.
- Chương đã đối chiếu: phần hàm mất mát Chương 2 và mục lục/§1.10 Google Doc, ngày 2026-12-07. Không báo đồng bộ toàn chương: Doc có năm chương, repo còn cấu trúc sáu chương và §1.9, phần hàm mất mát mang số §2.5. Không tự ghi đè các phần khác hoặc Chương 3 đang review. Cần tác giả quyết định cấu trúc chung trong T25.
- Không chạy test mô hình vì chỉ sửa bản thảo và hình; không huấn luyện, không đọc tập test.

- Lần kiểm tra bản in cuối: bảng tiếp tục sang trang kế tiếp; không báo bảng nằm trọn một trang. Đã căn trái riêng từng ô và giảm giãn dòng bằng các thuộc tính Docs hỗ trợ.

### 2026-12-07 — Viết gọn mục 2.3 theo vấn đề (Claude, main session)

Tác giả chốt sau ba vòng hỏi (grilling): câu văn chỉ dùng lời, không ký hiệu, không `_`; bố cục theo ba vấn đề; Bảng 2.1 tổng quan ở đầu mục, bỏ bảng cuối; mỗi kỹ thuật mô hình chốt dùng một hình (6 hình); bốn cách đã thử mỗi cách 2–3 câu, không công thức; ví dụ đời thường chỉ ở 2–3 chỗ; khoảng 2 trang A4; giữ [13], [23], [25], [26], [27].

- [x] Vẽ 6 hình (2.2)–(2.7) vào `docs/bao-cao/cong-thuc-2-3-gon/`, tự xem từng hình (mỗi dòng vẽ riêng rồi xếp chồng, căn trái; script `docs/bao-cao/cong-thuc-2-3-gon/ve_cong_thuc.py`, chạy `.venv/bin/python ve_cong_thuc.py <thư mục ra>`, STIX 16 pt, 300 dpi).
- [x] Viết bản nháp `tasks/T36-nhap-muc-2-3-gon.md`, đối chiếu số với artifact (tính lại trọng số lớp từ `ch3-v3.json`: 6,405 / 0,733 / 111,4 / 972,9 / 3,5 khớp).
- [x] Tác giả duyệt bản nháp (2026-12-07).
- [x] Ghi lên Doc (sao lưu trước, requiredRevisionId), chèn 6 hình. Đánh số tự động 2.3.1–2.3.3 chưa làm được: API không gắn đoạn mới vào danh sách `kix.list.44`; tác giả dùng chổi định dạng từ tiêu đề "Học đa nhiệm".
- [x] Sửa dẫn chiếu cũ: Ch3 "mục 2.4" → 2.3.2, "mục 2.5.3" → 2.4.3; 4.6 hai chỗ "mục 2.4" → 2.3.2; Ch2 "mục 2.5.2" → 2.4.2.
- [x] Đọc lại Doc kiểm tra.
- Để sau: đồng bộ cả Chương 2 repo với Doc (T25); dọn [20], [21], [22], [24] không còn được trích.

Kết quả ghi Doc (2026-12-07):
- Bản sao lưu trước khi ghi: Drive id `1ei68DC6A3L5hpbBllM2tz0Vw-CwAsisniwbeO8WnJI4`. Doc tạm chứa ảnh: `1SJ48bGNcVMnHf5RfP25v2BC4PT8v0S23ZGYZUAZJlt8` (xóa khi tác giả đồng ý).
- Thân 2.3 thay mới; mục lục còn 2.3.1–2.3.3; mở đầu Chương 2 đổi "(2.3, 2.4)" → "(2.3)", "(2.5)" → "(2.4)"; 5 dẫn chiếu cũ đã sửa, mỗi chỗ khớp đúng 1 lần.
- Bảng 2.1 (7×3, căn trái, gộp ô "Nhãn ngành không chắc chắn") và 6 bảng công thức không viền (hình giữa, số (2.x) phải).
- Kiểm tra lại: đọc API (0 dấu `_`, 0 `[[` trong 2.3; mục 2.4 Đánh giá giữ nguyên) và xuất PDF `outputs/t36-kiem-tra.pdf`, xem trang 14–18 theo số trang in.
- Còn lại cho tác giả: chổi định dạng cho 3 tiêu đề con; cập nhật mục lục và danh mục bảng trong giao diện Doc.

### 2026-12-07 — Bản 2.3 chỉ bằng lời (Claude, main session)

Sau khi đọc 15 khóa luận tham khảo (không bài nào đưa công thức hàm mất mát, đều tả bằng lời),
tác giả yêu cầu tả CE, SmoothL1 và các trọng số đi kèm bằng lời cho đơn giản.

- [x] Viết nháp `tasks/T36-nhap-muc-2-3-loi.md`: bỏ 6 hình (2.2)–(2.7), hai tiểu mục theo hai
  đầu ra (2.3.1 ngành, 2.3.2 lương), Bảng 2.1 bốn cột. Số giữ nguyên từ bản gọn (đã đối chiếu).
- [x] Tác giả duyệt nháp (2026-12-07). Khi ghi, thêm lại 1 câu về Cross-Entropy là quy tắc chấm
  điểm chuẩn [27], [25], [26] vào 2.3.1: mục 4.6 dẫn về "tính chất" này và đây là chỗ duy nhất
  trích ba nguồn đó.
- [x] Ghi lên Doc: sao lưu `1UBD8mhxCNh0hpy1l76tQtcFEauv1aKjMrApur_wAo30`; thay thân 2.3 (6 bảng
  công thức bị xóa cùng); mục lục còn 2.3.1–2.3.2 với tên mới; 3 dẫn chiếu "mục 2.3.2" (Ch3, 4.6
  hai chỗ) → "mục 2.3.1", mỗi chỗ khớp 1 lần; Bảng 2.1 3×4, căn trái, cỡ 11.
- [x] Đọc lại: API (0 hình, 0 `[[`, 0 "mục 2.3.2/2.3.3" ngoài mục) và PDF `outputs/t36-kiem-tra.pdf`,
  trang in 14–16. Tiêu đề con vẫn chưa đánh số tự động (chổi định dạng từ "Học đa nhiệm").
- Thư mục hình `docs/bao-cao/cong-thuc-2-3-gon/` không còn được Doc dùng; giữ lại, chờ tác giả quyết.
- [x] Chuẩn hóa số và dấu câu trong 2.3 (2026-12-07, theo yêu cầu tác giả): sau số thập phân
  không đặt dấu phẩy hay chấm phẩy câu (tách câu hoặc dùng "thì"), dãy mốc lương ngăn bằng
  dấu chấm phẩy (6; 10; 15; 20; 30 và 50). 9 chỗ, sửa cả Doc (mỗi chỗ khớp 1 lần) và
  `tasks/T36-nhap-muc-2-3-loi.md`.

### 2026-12-07 — Định dạng 2.3 và mục TÀI LIỆU THAM KHẢO (Claude, main session)

- [x] Định dạng 2.3 khớp các mục khác: 10 đoạn thân bỏ lùi lề 36 pt, căn đều hai bên. Hai tiêu đề
  con vẫn chưa vào danh sách đánh số `kix.list.44` (API chỉ tách được đoạn đã có trong danh sách,
  đã thử trên bản sao rồi bỏ vào thùng rác); tác giả dùng chổi định dạng.
- [x] Đánh số trích dẫn liền theo lần xuất hiện: [23]→[20] Wan 2023, [27]→[21] Gneiting & Raftery
  2007, [25]→[22] Peterson 2019, [26]→[23] Uma 2020 — trên Doc, nháp và `03-chuong-2-tong-quan.md`.
- [x] Thêm [20]–[23] vào `docs/bao-cao/08-tai-lieu-tham-khao.md` (nguồn: research_notes đã mở đọc).
- [x] Chèn mục TÀI LIỆU THAM KHẢO (23 mục, IEEE, thụt treo 28 pt, căn trái, tên tạp chí/hội nghị
  in nghiêng) trước PHỤ LỤC trên Doc; sang trang trước cả hai. Sao lưu trước khi chèn:
  `1eciItcjP0cmB0qlOPLx9CZZ97uD20d2namxu_wZTnv4`. Kiểm PDF trang in 34–36.
- Ghi chú: [6], [8]–[12] có trong danh mục nhưng thân Doc hiện chưa trích (chờ Chương 5 lên Doc).
- [x] Trích [8] Huber 1964 ở đoạn SmoothL1 (2.3.2): thêm câu "Đây là một dạng của hàm mất mát
  Huber [8]." trên Doc (khớp 1 lần) và nháp. Thứ tự số chưa theo lần xuất hiện đầu ([8] đứng sau
  [20]–[23]); xếp lại khi lắp bản cuối như `08-tai-lieu-tham-khao.md` đã ghi.
- [x] Bỏ in đậm 8 chữ dẫn đầu đoạn trong 2.3 theo yêu cầu tác giả (Doc và nháp); tiêu đề con và
  hàng tiêu đề Bảng 2.1 giữ in đậm.
- [x] Gắn số tiêu đề con theo yêu cầu tác giả: gõ "2.3.1.", "2.3.2." + tab vào đầu hai tiêu đề
  (lề 36/54 pt như tiêu đề cấp 3 tự đánh số). Số gõ tay, không tự đổi nếu chèn thêm mục; kiểm
  PDF trang in 14–15, khớp kiểu "2.2.3. Học đa nhiệm".
