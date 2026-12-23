# 057 — Bỏ hướng IR / trần accuracy khỏi báo cáo, trên bản sao Doc

**Mục tiêu:** theo yêu cầu tác giả 2026-12-21, loại khỏi báo cáo mọi nội dung về tỷ lệ bất nhất nhãn (IR),
trần accuracy 0,8079, các mốc 0,8133 / 0,7879 và kết luận độ lệch–phương sai dựa trên chúng. Sửa trên
**bản sao** Doc, không ghi đè Doc gốc, không chạy thực nghiệm mới.

## Việc

- [x] Đọc toàn bộ Doc (bản chụp 2026-12-21, Doc gốc không đổi sau 10:08)
- [x] Tạo bản sao `1zS4u85OlAnNJp6h6Ie5XgzqjnmLCt1dorU7pkjgztM0`
- [x] Sửa Chương 1, 2, 4, 5 và tài liệu tham khảo; Chương 3 không cần sửa
- [x] Vẽ lại Hình 4.3 không có cột mốc tham chiếu (`bv-12c-…-khong-tran.png`), thay vào bản sao
- [x] Rà từ khóa trên bản xuất văn bản của bản sao; sửa in đậm kế thừa ở bốn gạch đầu dòng
- [x] Bảng tổng hợp thay đổi: `reports/Bỏ IR khỏi báo cáo – bảng thay đổi.md`
- [x] Tác giả duyệt, yêu cầu ghi toàn bộ vào Doc gốc (2026-12-21)
- [ ] Tác giả làm mới DANH MỤC HÌNH / BẢNG trong Doc gốc
- [x] Đồng bộ `docs/bao-cao/` theo Doc gốc (Rule 15): Chương 1, 2, 4, 5 và tài liệu tham khảo

## Xong khi

Tác giả duyệt bản sao và repo được đồng bộ theo bản đã duyệt.

## Nhật ký

- 2026-12-21 — Tạo bản sao, áp 102 lệnh sửa + thêm dòng (6) Bảng 5.1 + thay ảnh Hình 4.3. Rà từ khóa:
  không còn IR, trần, 0,8079, 0,8133, 0,7879, 0,1275, 0,1157, nhãn đa số, Liu–Setiono. Xóa [24], [25];
  [26] → [24]. Chờ tác giả duyệt.
- 2026-12-21 — Tác giả quyết: giữ Bảng 4.13 và Hình 4.9 (4.8.2) như hiện tại; không sửa thêm bản sao.
- 2026-12-21 — 5.2.1 trong bản sao: bỏ ba gạch đầu dòng có câu dẫn in đậm, viết lại thành ba đoạn văn thường; số liệu giữ nguyên.
- 2026-12-21 — Đổi thuật ngữ "thiếu khớp" thành "chưa khớp" (underfitting) ở 2.4.2 và 2.4.3 của bản sao (3 chỗ), sửa "sai số huấn luyện đã cao" thành "còn cao".
- 2026-12-21 — Tác giả yêu cầu ghi hết vào bản chính, không cần bản nháp. Doc gốc chưa đổi từ 03:08Z (trước lúc tạo bản sao) và có cấu trúc trùng bản sao lúc đầu, nên áp lại đúng 8 lô lệnh (134 lệnh) vào Doc gốc. So sánh sau khi áp: 1.223 đoạn trùng khớp với bản sao về chữ, in đậm, gạch đầu dòng, căn lề; chữ xuất ra chỉ khác ở các comment của tác giả (Doc gốc giữ nguyên). Đồng bộ repo: 1.5, 1.6, 1.9; 2.4.2–2.4.4; 4.6, 4.8, 4.8.1, 4.10; 5.1, 5.2.1, 5.2.2, 5.2.4, 5.3; tài liệu tham khảo; bỏ trỏ tới `t24-ceiling.json` trong các khối nguồn số liệu. Bản sao chưa xóa, chờ tác giả quyết.
- 2026-12-21 — Bỏ ba công thức (2.7)–(2.9) ở 2.4.2 (định nghĩa đã có bằng lời ngay câu trên); 4.8.1 nêu khoảng cách train–dev bằng lời, số giữ nguyên. Sửa cả Doc gốc và repo.
- 2026-12-23 — Theo yêu cầu tác giả, chuyển bản sao vào thùng rác Drive (không có comment, không có sửa đổi nào ngoài các lệnh đã áp vào Doc gốc).
