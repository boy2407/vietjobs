# 041 — Kiểm tra văn Chương 3 (Google Doc) và sửa theo quyết định của tác giả

**Status:** doing · **Assignee:** Claude (main session) · **Updated:** 2026-12-09

## Goal
Chạy `/kiem-tra-van` trên Chương 3 của Doc, sửa những điểm tác giả đã chốt, giữ repo và Doc khớp nhau (Rule 15).

## Checklist
- [x] Kiểm tra văn Chương 3: 17 điểm, 4 việc cần tác giả
- [x] Bỏ đoạn PSI ở 3.2.3 (tác giả: "bỏ PSI không cần viết")
- [x] 3.4.2: bỏ danh sách bộ mã hóa của bài [14], vì đề tài chỉ dùng năm bộ mã hóa
- [ ] Tác giả chốt cách xử lý con số 10,65 % (đo lại trên 30.279 tin hay ghi rõ phạm vi 47.707 tin)
- [ ] Sửa các điểm còn lại sau khi tác giả duyệt

## Done when
Các điểm đã duyệt có ở cả `docs/bao-cao/04-chuong-3-phuong-phap.md` và Doc, và lượt kiểm tra lại không còn lỗi.

## Log
- 2026-12-09: Kiểm tra văn Chương 3. Bỏ PSI ở 3.2.3 và danh sách bộ mã hóa của [14] ở 3.4.2, trong cả repo và Doc (`batchUpdate` có kèm `requiredRevisionId`). Xuất lại Doc ra văn bản và so với bản trước: chỉ khác đúng hai chỗ này. Đối chiếu Rule 15 cho hai đoạn này: repo và Doc khớp nhau.
