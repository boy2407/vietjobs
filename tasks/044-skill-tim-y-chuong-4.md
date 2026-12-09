# 044 — Skill `tim-y` và dàn ý Chương 4

Mục tiêu: Chương 4 trên Doc chỉ có đề mục. Tác giả yêu cầu (2026-12-09) đọc MỤC LỤC và tìm ý trong repo, và tạo skill cho việc này.

- [x] `.claude/skills/tim-y/SKILL.md`; `dan-y` chuyển sang `tim-y` khi chương trống; `viet-lai` nhận mốc `tim-y:`
- [x] `tasks/dan-y/chuong-4.md` + `chuong-4.goc.txt`, commit mốc
- [ ] Tác giả sửa dàn ý, chạy `/viet-lai 4`

## Nhật ký

- 2026-12-09 — Dàn ý Chương 4 dựng từ repo, chỉ số v3 có tệp nguồn; số chính của mô hình chốt, RNN, Dense, sàn đã đối chiếu với metrics.json. Bỏ các số không có tệp (t24-logit-adjust.json, t24-semantic.json, variance-v3.json không có trong repo). 4.7.4 và 4.8.2 chưa có ý cho mô hình chốt.
- 2026-12-09 — Tác giả bỏ cụm "hạt giống": dàn ý Chương 4 đổi thành "chạy 5 lần" / "chạy một lần"; trên Doc sửa hai câu ở Chương 1 ("mỗi cấu hình chạy 5 lần") và Chương 2 mục 2.4.2 ("khi chạy lại nhiều lần") bằng replaceAllText có requiredRevisionId. Hai câu này không có trong tệp repo Chương 1, 2 (repo lệch Doc từ trước).
