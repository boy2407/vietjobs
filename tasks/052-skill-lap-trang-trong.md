# 052 — Skill `lap-trang-trong`: lấp trang trống trên Doc khóa luận

## Goal
Tác giả thấy nhiều trang giữa chương trống nhiều trong trình soạn Google Docs (trang in 24, 26, 36, 37, 38, 39, 47, 48, 51). Làm skill đo trang trống đúng như trình soạn và sửa với ít thay đổi nội dung nhất; viết lại hoặc rút gọn đoạn văn chỉ khi tác giả duyệt từng đoạn.

## Checklist
- [x] `.claude/skills/lap-trang-trong/layout_ops.py`: dời hình, đổi cỡ hình, giãn dòng ảnh, giữ/cho ngắt bảng, đo PDF; mọi lệnh ghim revision, tìm đoạn theo chữ
- [x] `editor_pages.js`: đo % trống từng trang trong trình soạn (đọc canvas)
- [x] `SKILL.md`
- [ ] Chạy trên 9 trang tác giả nêu

## Done when
Skill có trong repo, đo trong trình soạn khớp với ảnh chụp, và chạy xong trên 9 trang (trang nào còn trống thì ghi lý do).

## Log
- 2026-12-14: Viết skill. Claude in Chrome chưa kết nối; Doc xem được bằng link nên dùng trình duyệt có sẵn của ứng dụng. Đo trình soạn: trang in 24 (28 %), 25 (15 %), 26 (18 %), 28 (14 %), 36 (35 %), 37 (18 %), 38 (11 %), 39 (19 %), 43 (14 %), 47 (29 %), 48 (24 %), 51 (46 %), 21–22 (11 %, 21 %). Trên PDF xuất, trang 36, 37, 47, 48 chỉ trống 2–6 %: hai cách ngắt trang khác nhau. Đối chiếu ảnh trang 51: khớp.
- 2026-12-14: Chạy skill trên Doc, đo trong trình soạn sau mỗi bước. Đã làm: Hình 3.2–3.4 xuống sau đoạn "Kinh nghiệm nói nhiều hơn…"; thu Hình 3.4 còn 84 %; xóa dòng trống trước "Chương 4." (nó tràn thành một trang trắng); Hình 4.5 xuống sau đoạn "Đầu RNN quá khớp…"; Hình 4.9 xuống sau đoạn "62 trong 120 cặp…". Thử đưa Hình 4.1 về cuối 4.2.1: trang 36 thành 52 % nên trả lại. Doc còn 76 trang; trang in 24, 26, 28, 39 cũ (nay 38), 47, 48, 51 và 52–54 đã kín. Còn trống: 21 (11 %), 22 (21 %, Hình 3.1 cao 344 pt), 25 (15 %, Hình 3.4 không vừa sau 3.2–3.3), 35 (35 %, Hình 4.1), 36 (18 %) và 37 (11 %) (Hình 4.2 cao 449 pt), 38 (19 %, Bảng 4.4 sáu dòng), 42 (14 %, đề mục 4.7.1). Các chỗ này không lấp được bằng bố cục mà không thu hình dưới 80 %; cần tác giả chọn có rút gọn chữ hay không. Repo: dời các khối hình tương ứng ở chương 3, 4.
- 2026-12-14: Tác giả duyệt A, C, D, không làm B (xem `tasks/052-de-xuat-rut-gon.md`). Đã ghi vào Doc (replaceAllText ghim phiên bản) và vào `05-chuong-4-thuc-nghiem.md`. Đo lại trong trình soạn: trang 35 vẫn trống 35 %, 36 trống 18 %, 37 trống 11 %; chữ ngắn đi chưa đủ chỗ cho Hình 4.1.
