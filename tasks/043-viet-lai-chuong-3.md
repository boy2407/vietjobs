# 043 — Viết lại Chương 3 theo dàn ý (dan-y → viet-lai)

Mục tiêu: chạy thử cặp skill `dan-y` / `viet-lai` trên Chương 3, theo các ý tác giả bỏ trong
`tasks/dan-y/chuong-3.md`, rồi đồng bộ repo và Google Doc (Rule 15).

- [x] Dàn ý chương 3 + bản gốc, commit mốc 20c8a18
- [x] Tác giả sửa dàn ý (bỏ 507 nhóm, hạt giống, tin đăng lại, 14 dòng dev, χ², Bảng 3.4 cũ, mốc đoán lớp lớn nhất, epoch, sửa nhãn 47 tin, tham chiếu Chương 4)
- [x] Viết lại `docs/bao-cao/04-chuong-3-phuong-phap.md`; thêm mục 3.3.4 Tỷ lệ công bố lương theo ngành (nguồn `artifacts/eda/summary.json`)
- [x] Ghi vào Doc, đối chiếu lại
- [ ] Tác giả bấm làm mới MỤC LỤC và danh mục bảng trên Doc

Xong khi: Chương 3 trên Doc và trong repo khớp nhau; mục lục tự động đã làm mới.

## Nhật ký

- 2026-12-09 — Ghi Doc qua hai batchUpdate có `requiredRevisionId` (25 replaceAllText, rồi xóa 3 khối đoạn và chèn mục 3.3.4). Bảng 3.5–3.8 đổi số thành 3.4–3.7. Chương 2 trên Doc: "(mục 3.3.4)" ở đoạn CafeBERT → 3.3.5.
- 2026-12-09 — Đối chiếu Chương 3: xuất Doc (revision AIABs5-66oc5vKO1rW8j_Dgts…), mọi đoạn văn, chú thích bảng/hình trong repo đều có nguyên văn trong Doc; không còn chữ nào của các ý đã bỏ. Kết quả: khớp. Đề mục chưa so trong MỤC LỤC vì mục lục tự động chưa làm mới.
- 2026-12-09 — Ngoài phạm vi, chưa sửa: Chương 2 trong repo lệch Doc từ trước (thiếu câu "(mục 3.3.4)"); Doc 2.4.3 còn câu "mức nhiễu đo ở mục 3.2".
