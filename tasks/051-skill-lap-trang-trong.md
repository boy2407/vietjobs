# 051 — Skill `lap-trang-trong`: lấp trang trống trên Doc khóa luận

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
