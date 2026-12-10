# 046 — Skill `kiem-tra-trinh-bay`: kiểm tra trình bày báo cáo

**Status:** done · **Assignee:** Claude (main session) · **Updated:** 2026-12-10

## Goal
Một skill kiểm tra cách trình bày của Google Doc báo cáo theo mẫu trường (00-index §4): lề, font, cỡ chữ, căn lề, giãn dòng, thụt đầu dòng, đề mục so với MỤC LỤC, chú thích hình/bảng, DANH MỤC cũ, bảng/đề mục bị ngắt trang xấu, hình mờ, font lạ, thuật ngữ tiếng Anh và tên riêng viết không thống nhất.

## Checklist
- [x] `.claude/skills/kiem-tra-trinh-bay/check_layout.py`: đọc Doc JSON + PDF xuất từ Docs (`gws`, poppler), chạy bằng `/usr/bin/python3`, không cần thư viện ngoài
- [x] `.claude/skills/kiem-tra-trinh-bay/SKILL.md`: đo → xem ảnh từng trang bị gắn cờ → xét thuật ngữ → báo cáo theo trang
- [x] Chạy thử trên Doc (revision ngày 2026-12-10, 71 trang); xem trang 35, 46, 62 để xác nhận ba lỗi ngắt trang là thật

## Done when
Skill có trong repo và chạy hết trên Doc thật.

## Log
- 2026-12-10: Viết script và skill. Lần chạy đầu bắt được: DANH MỤC HÌNH/BẢNG đã cũ; 40/87 đề mục gõ số tay; Bảng 3.4 sang trang không lặp dòng tiêu đề; đề mục 4.2 và 5.1.2 nằm cuối trang; 241 đoạn không thụt đầu dòng 1,27 cm; font lạ (Cambria, Arial, emoji ở trang 71); cách viết lệch (`cafebert`/`CafeBERT`, `vietjobs`/`VietJobs`). Chưa sửa gì trên Doc.
