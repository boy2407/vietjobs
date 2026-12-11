# 044 — Skill `tim-y` và dàn ý Chương 4

Mục tiêu: Chương 4 trên Doc chỉ có đề mục. Tác giả yêu cầu (2026-12-09) đọc MỤC LỤC và tìm ý trong repo, và tạo skill cho việc này.

- [x] `.claude/skills/tim-y/SKILL.md`; `dan-y` chuyển sang `tim-y` khi chương trống; `viet-lai` nhận mốc `tim-y:`
- [x] `tasks/dan-y/chuong-4.md` + `chuong-4.goc.txt`, commit mốc
- [x] Tác giả sửa dàn ý, chạy `/viet-lai 4`
- [x] Viết Chương 4 vào `docs/bao-cao/05-chuong-4-thuc-nghiem.md` và Doc
- [ ] Tác giả quyết 4.7.4 (trống), tên mục 4.8.2, trích dẫn SCE/GCE/nhãn mềm; bấm làm mới MỤC LỤC và danh mục bảng

## Nhật ký

- 2026-12-09 — Dàn ý Chương 4 dựng từ repo, chỉ số v3 có tệp nguồn; số chính của mô hình chốt, RNN, Dense, sàn đã đối chiếu với metrics.json. Bỏ các số không có tệp (t24-logit-adjust.json, t24-semantic.json, variance-v3.json không có trong repo). 4.7.4 và 4.8.2 chưa có ý cho mô hình chốt.
- 2026-12-09 — Tác giả bỏ cụm "hạt giống": dàn ý Chương 4 đổi thành "chạy 5 lần" / "chạy một lần"; trên Doc sửa hai câu ở Chương 1 ("mỗi cấu hình chạy 5 lần") và Chương 2 mục 2.4.2 ("khi chạy lại nhiều lần") bằng replaceAllText có requiredRevisionId. Hai câu này không có trong tệp repo Chương 1, 2 (repo lệch Doc từ trước).
- 2026-12-09 — `/viet-lai 4`: thay phần `# CHƯƠNG 4` cũ (số bộ chia cũ) trong repo bằng bản viết từ dàn ý. Bỏ khỏi bài vì không có tệp: điều chỉnh logit 0,4532; 799 tin ngắn (logs/t23-chunk-gate.txt không có).
- 2026-12-09 — Ghi Doc: chèn 94 đoạn sau đề Chương 4 (một batchUpdate có requiredRevisionId, đặt kiểu từng đoạn, 23 chỉ số dưới), rồi tạo và điền 12 bảng (Bảng 4.1–4.12). Đối chiếu: xuất Doc, mọi đoạn văn, chú thích và ô bảng của repo đều có trong Doc, không còn chỗ giữ chỗ. Kết quả: khớp.
- 2026-12-11 — author asked to write 4.7.4 to the Doc. Prose (5 paragraphs) built from outline points 4.7.4-1..4;
  every number re-read from `predictions_dev.parquet` (pyarrow 26.0.1 installed in `.venv`) and `dev.csv` rows
  42/114/990. Written under the Doc's 4.7.4 heading with `requiredRevisionId`, NORMAL_TEXT justified; re-read
  matches. Same text plus source block in `05-chuong-4-thuc-nghiem.md`. 4.7.4 is no longer empty; 4.8.2 still open.
