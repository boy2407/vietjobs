# Bàn giao viết báo cáo ĐATN: dán toàn bộ file này vào phiên Claude Code mới

Bạn sẽ tiếp tục viết báo cáo khóa luận cho repo VietJobs, trên nhánh `t22-cot-moi-loc-xung-dot`.
Hãy trả lời tôi bằng tiếng Việt và trả lời ngắn.

## Đọc trước, theo thứ tự

1. `AGENTS.md` (= `CLAUDE.md`): Rule 5, 7, 10, 11 nói về báo cáo.
2. `docs/bao-cao/quy-uoc-viet.md`: văn phong, cách ghi Google Doc an toàn, id các tài liệu.
3. `tasks/T25-muc-luc-v3.md`: mục lục đã chốt và ý chính của từng mục.
4. Nháp của từng chương: `tasks/T29-nhap-chuong-2.md`, `tasks/T29-nhap-chuong-3-muc-3.2.2.md`,
   `tasks/T29-nhap-chuong-4-muc-4.6.md`, `tasks/T29-nhap-4.1-do-do.md`.

## Trạng thái

- Bản chính là Google Doc `18Dee72OQjqRkTHYu-vMBZmSZ1FKdpAOzrM3lQlo3pTw`. Bản markdown trong `docs/bao-cao/` cũ hơn bản Doc.
- Chương 1 và Chương 2 đã viết xong vào Doc, tác giả tạm chấp nhận.
- Việc tiếp theo là Chương 3, rồi lần lượt đến Chương 4 và 5. Viết xong mỗi chương thì dừng lại cho tác giả review.
- Chỉ dùng dữ liệu v3 (`VIETJOBS_SPLITS=splits-sal17-11c`, run id có `sal17`).
- Mô hình chốt: `dl-mtl-cafebert-rnn-sal17chunk-h256-s42`.

## Cách làm mỗi chương

1. Đọc mục lục của chương đó trong Doc (`gws docs documents get`) và khung trong T25.
2. Viết nháp vào `tasks/T29-nhap-chuong-<N>.md`. Mọi con số phải có nguồn: `metrics.json`, `summary.json`
   hoặc một dòng `sal17` trong `docs/04-results.md`.
3. Chạy `/kiem-tra-van`, `/kiem-tra-chinh-xac`, `/soi-lap-luan` trên bản nháp rồi sửa theo kết quả.
4. Đưa nháp cho tôi duyệt. Chỉ ghi vào Doc sau khi tôi đồng ý, và làm theo mục 3 của `quy-uoc-viet.md`:
   sao lưu trước, kèm `requiredRevisionId`.
5. Commit theo từng bước nhỏ, khoảng 100 dòng mỗi commit. Không ghi tên AI vào commit. Chỉ push khi tôi bảo.

## Trên máy mới

- Nếu `gws` báo lỗi xác thực, chạy `gws auth login` rồi mở URL nó in ra.
- `artifacts/` và `data/` không có trong git. Nếu cần một con số mà máy này không có file nguồn,
  hãy hỏi tôi, đừng tự đoán.
