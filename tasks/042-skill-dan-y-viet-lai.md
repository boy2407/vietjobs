# 042 — Hai skill: liệt kê ý từng chương (`dan-y`) và viết lại theo dàn ý (`viet-lai`)

**Status:** done · **Assignee:** Claude (main session) · **Updated:** 2026-12-09

## Goal
Tác giả đọc danh sách ý của mỗi chương, sửa nội dung và hướng viết ngay trên danh sách, rồi một skill viết lại chương theo bản đã sửa.

## Checklist
- [x] `.claude/skills/dan-y/SKILL.md`: xuất chương từ Doc → `tasks/dan-y/chuong-N.md` (ý có mã, dòng `> Hướng:`) + bản gốc `chuong-N.goc.txt`, commit làm mốc
- [x] `.claude/skills/viet-lai/SKILL.md`: đọc diff so với mốc → danh sách sửa → nguồn số → nháp → `/kiem-tra-van`, `/kiem-tra-chinh-xac` → tác giả duyệt → ghi Doc, đối chiếu Rule 15
- [ ] Chạy thử `/dan-y` trên một chương (chờ tác giả chọn chương)

## Done when
Hai skill có trong repo; lần chạy thử đầu tiên do tác giả quyết định.

## Log
- 2026-12-09: Viết hai skill. Chưa chạy thử trên chương nào.
