# 046 — Skill `kiem-tra-trinh-bay`: kiểm tra trình bày báo cáo

**Status:** done · **Assignee:** Claude (main session) · **Updated:** 2026-12-11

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
- 2026-12-11: Chạy trọn skill trên Doc 71 trang, xem ảnh 27 trang có bảng hoặc hình. Kết quả ở [046-ket-qua-kiem-tra-2026-12-11.md](046-ket-qua-kiem-tra-2026-12-11.md): 14 điểm theo trang, 6 điểm toàn văn bản, 7 điểm thuật ngữ. Thêm vào script hai phần còn thiếu mà lần xem bằng mắt phát hiện: quét từ trong ô bảng, báo đề mục không có nội dung. Chưa sửa gì trên Doc.
- 2026-12-11: Tác giả gửi ảnh trình soạn Docs: Bảng 3.3, 3.6, 3.7, 4.13 có dòng tiêu đề nằm một mình cuối trang. Trên PDF xuất (80 trang) cả bốn bảng nằm gọn một trang, nên đây là chênh lệch ngắt trang giữa trình soạn và bản xuất. Ghi điều này vào SKILL.md. Sửa cách dò dòng bảng (tìm một hai chữ đầu của mọi ô, lấy chỗ gặp sớm nhất): bỏ được lỗi báo nhầm Bảng 4.8 và mất dấu từ mục 4.6. Trên PDF còn: Bảng 3.4 sang trang không lặp tiêu đề; Bảng 4.2, 4.4, 4.14 sang trang nhưng có lặp tiêu đề.
- 2026-12-12: Tác giả yêu cầu không để trang trống nhiều giữa chương (cuối chương thì được). Trên PDF 82 trang có 12 trang giữa chương trống hơn 1/4. 7 chỗ do "ngắt trang trước đoạn" đặt trên 3.3.2, Bảng 4.2, 4.4.2, 4.5, 4.5.2, 4.7, Bảng 4.14. Đã gỡ 7 thuộc tính này bằng một batchUpdate có ghim revision (chỉ đổi `pageBreakBefore`, không đổi chữ). PDF còn 80 trang. Bảng 3.4, 4.2, 4.4, 4.14 giờ sang trang nhưng có lặp dòng tiêu đề. Còn 5 trang trống 26–51 % trước Hình 3.2, 4.1, 4.2, 4.5, 4.10: hình cao không vừa phần trang còn lại, tác giả quyết định thu nhỏ hình hay chuyển đoạn văn.
- 2026-12-13: Đặt giãn dòng 1,0 cho 5 đoạn chỉ chứa hình (Hình 3.2, 4.1, 4.2, 4.5, 4.10), batchUpdate có ghim revision. Hình 4.10 lên được trang trước; Hình 4.11, 4.12 bị đẩy theo (trang PDF 68, 69 trống 28 %, 52 %). Đo mức thu nhỏ cần để hình vừa phần trang còn lại: Hình 3.2 còn 67 %, 4.1 còn 76 %, 4.2 còn 62 %, 4.5 còn 97 %. Ba hình đầu nhỏ quá mức đọc được nhãn, chờ tác giả chọn: thu nhỏ hay chuyển đoạn văn lên trước hình. API Docs không đổi cỡ hình có sẵn được; thu nhỏ phải chèn lại hình rồi xóa hình cũ.
- 2026-12-13: Theo lựa chọn của tác giả (chuyển đoạn văn thay vì thu nhỏ hình), chuyển hai đoạn lên trước hình trên Doc và trong `05-chuong-4-thuc-nghiem.md`: "Đầu ngành bắt đầu quá khớp…" lên trước Hình 4.5, "Bộ dữ liệu này chỉ dùng…" lên trước Hình 4.11. Chữ không đổi. PDF 80 trang: Hình 4.5 và 4.10–4.12 hết để trống trang trước. Còn trống 29–48 % trước Hình 3.2, 4.1, 4.2 (sau hình là mục mới, không có đoạn cùng mục để chuyển), và 31 % trước Hình 4.6, 37 % trước Hình 4.8 (mới xuất hiện sau khi trang dịch).
- 2026-12-13: Theo lựa chọn của tác giả (cho hình sang mục sau), dời trên Doc và trong repo: Hình 3.2–3.3 xuống sau đoạn đầu 3.3.3; Hình 4.1 xuống sau danh sách năm bước của 4.2.2; Hình 4.2 xuống cuối 4.3; Hình 4.6–4.7 xuống sau đoạn "Tóm lại…"; Hình 4.8 xuống sau đoạn "Năm cặp này…". Hình chèn lại đúng cỡ cũ, chú thích giữ nguyên. PDF 80 trang còn trống >20 %: trang 50 (49 %, trước Hình 4.2, hình cao 449 pt), 65 (32 %, trước Hình 4.9), 38, 61, 67 (21–24 %).
- 2026-12-13: Theo yêu cầu tác giả, trên Doc: thay tab sau số mục bằng một dấu cách ở 38 tiêu đề gõ số tay (Chương 4–5, 2.3.x, 4.x, 5.x…); bỏ in đậm 29 cụm mở đầu đoạn/mục danh sách (3.4, 5.2, 5.3). Đọc lại Doc: 0 tab trong tiêu đề, 0 chữ in đậm ngoài tiêu đề, chú thích và trang bìa. Repo: bỏ 33 cụm in đậm tương tự trong `docs/bao-cao/`. Thêm hai quy tắc vào `quy-uoc-viet.md` §1. 44 tiêu đề do Docs tự đánh số vẫn cách 3–13 pt sau số (Docs đặt bằng tab của danh sách, API không đổi được).
