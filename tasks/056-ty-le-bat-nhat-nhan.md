# 056 — Tỷ lệ bất nhất nhãn theo tập trường đầu vào

Mục tiêu: đo IR (Liu & Setiono [24]) trên train v3 với năm cấu hình trường, và đề xuất sửa các luận điểm về trần accuracy, độ lệch, phương sai ở Chương 1–5.

- [x] Thực nghiệm độc lập `experiments/label_inconsistency/` (script, test, notebook, CSV, hình)
- [x] Tái lập 0,8079 (họ A Exp3); họ M Exp4 khớp 507 nhóm / 1.034 tin ở §4.8.2
- [x] Bản hướng dẫn chỉnh sửa và dàn ý từng chương (`report/`)
- [ ] Tác giả chọn số ba trường: 0,8079 (họ A) hay 0,8107 (họ M)
- [ ] Tác giả xác nhận dùng lại 507 / 1.034 ở Chương 3 (đã nằm trong danh sách bỏ ngày 2026-12-09)
- [ ] Tác giả duyệt dàn ý, rồi `/viet-lai` ghi repo và Doc (Rule 15)

Xong khi: Chương 1–5 trên repo và Doc dùng một số trần duy nhất, có phạm vi rõ, và không còn câu gọi trần ba trường là trần của mô hình 11 trường.

## Nhật ký
- 2026-12-21 (Claude): chạy `analysis.py`; 7/7 kiểm tra đạt. IR có điều kiện ổn định 42–43 % ở mọi cấu hình. Doc đọc qua Drive (sửa lần cuối 2026-12-21T03:08:07Z). Chưa sửa báo cáo.
