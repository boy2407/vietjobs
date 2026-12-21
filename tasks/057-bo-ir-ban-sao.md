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
- [ ] Tác giả duyệt bản sao, quyết các điểm ở mục 6 của bảng thay đổi, làm mới DANH MỤC HÌNH / BẢNG
- [ ] Khi bản sao thành bản chính: đồng bộ `docs/bao-cao/` (Rule 15)

## Xong khi

Tác giả duyệt bản sao và repo được đồng bộ theo bản đã duyệt.

## Nhật ký

- 2026-12-21 — Tạo bản sao, áp 102 lệnh sửa + thêm dòng (6) Bảng 5.1 + thay ảnh Hình 4.3. Rà từ khóa:
  không còn IR, trần, 0,8079, 0,8133, 0,7879, 0,1275, 0,1157, nhãn đa số, Liu–Setiono. Xóa [24], [25];
  [26] → [24]. Chờ tác giả duyệt.
- 2026-12-21 — Tác giả quyết: giữ Bảng 4.13 và Hình 4.9 (4.8.2) như hiện tại; không sửa thêm bản sao.
- 2026-12-21 — 5.2.1 trong bản sao: bỏ ba gạch đầu dòng có câu dẫn in đậm, viết lại thành ba đoạn văn thường; số liệu giữ nguyên.
- 2026-12-21 — Đổi thuật ngữ "thiếu khớp" thành "chưa khớp" (underfitting) ở 2.4.2 và 2.4.3 của bản sao (3 chỗ), sửa "sai số huấn luyện đã cao" thành "còn cao".
