# tasks/ — overview

Detail sheets for board sections that outgrew [TASKS.md](../TASKS.md). Each sheet holds its
own rows, status and log; status is authoritative **in the sheet**.

| ID | Task | Status | Assignee | Last updated |
|---|---|---|---|---|
| T14 | Label noise, Vietnamese text and salary follow-ups (12 stories, [sheet](T14-nhieu-nhan-va-van-ban.md)) | doing (T14.1, T14.3, T14.10 done; T14.2, T14.4 human: Nghĩa) | Claude (main session) | 2026-10-17 |
| T2.6–T2.8 | Cấu trúc nhóm train/dev, top-1 trong tập nhãn, soft target (3 stories, [thư mục](user-stories/README.md)) | done | Claude (main session) | 2026-10-17 |
| T15 | Salary on dataset v8, PhoBERT and CafeBERT, Dense and RNN, on vast.ai ([sheet](T15-v8-luong.md)) | todo (T15.1 needs the author to rent) | Claude | 2026-10-17 |
| T16 | Train lại 15 run T11 có dev lệch Mac, đuôi `-r2` ([sheet](T16-train-lai-r2.md)) | doing (Đợt 8, 9 đang chạy) | Claude | 2026-10-19 |
| T17 | Đợt 17: 4 MTL RNN còn lại + chấm Test/Ext37K ([sheet](T17-dot17-mtl-rnn-cham-diem.md)) | doing (train trên vast 5090) | Claude | 2026-10-21 |
| T18 | MTL RNN `-v2` còn lại (XLM-R, BamiBERT), checkpoint an toàn, sheet và tài liệu ([sheet](T18-mtl-rnn-v2-con-lai.md)) | todo (chờ thuê máy và `gws auth login`) | Claude | 2026-10-21 |
| T19 | Tuần 9: 1k tin ext37k-sal (CM + lương vs dev), `nhóm_nghề_khác`, tứ phân vị lương ≥ 100tr ([sheet](T19-tuan9-phan-tich.md)) | done | Claude (main session) | 2026-10-30 |
| T20 | Viết lại báo cáo theo mẫu KLTN UIT, chốt CafeBERT, xuất LaTeX ([sheet](T20-bao-cao-theo-mau-uit.md)) | doing | Claude (main session) | 2026-11-05 |
| T21 | Trùng gần test↔train mà `group_key` bỏ sót: đo, ghi báo cáo, quyết cách xử lý; đo lại trên v3 ([sheet](T21-trung-gan-test-train.md)) | done (v3 đo 2026-12-04; tác giả: không đưa vào báo cáo) | Claude (main session) | 2026-12-04 |
| T22 | Salary-disclosed train, conflict filter, extra columns, oversampling — CafeBERT Dense R0–R4 ([sheet](T22-cot-moi-loc-xung-dot.md)) | doing | Claude (main session) | 2026-11-23 |
| T23 | Split `splits-sal17`: tin có lương, bỏ trùng 17 cột khác nhãn, chia lại 8:2→9:1 ([sheet](T23-split-sal17.md)) | doing | Claude (main session) | 2026-11-24 |
| T23-train | Retrain 6 structures × 5 encoders on `splits-sal17-11c` (90 runs, Dense 5 seeds, shared hyper-parameters, test + ext37k), one vast rental ≤ 15 USD ([sheet](T23-train-lai.md)) | todo (author rents rental 28) | Claude (main session) | 2026-11-24 |
| T24 | Label-noise ceiling and error sources on `splits-sal17-11c` (ceiling ≈ 0.81, five class pairs) ([sheet](T24-tran-nhan-11c.md)) | doing (T24.2: author decides) | Claude (main session) | 2026-11-26 |
| T25 | Sắp lại mục lục khóa luận theo ghi chú đỏ, viết lại theo v3 ([sheet](T25-muc-luc-v3.md)) | doing (Rule 15; đã đối chiếu phần hàm mất mát sau sáu chỉnh sửa; Doc §2.3 và repo §2.5, còn chèn phương trình; Ch1 còn lệch Doc; Ch3 đang review) | Codex (main session) | 2026-12-04 |
| T26 | Tuần 9 làm lại trên dữ liệu sạch v3 bằng CafeBERT MTL-RNN, tab "Tuần 9 - V3", đổi Rule 8 ([sheet](T26-tuan9-v3-cafebert.md)) | done | Claude (main session) | 2026-11-30 |
| T27 | Đo lại phân tích dữ liệu trên dữ liệu sạch v3 theo Rule 8 mới ([sheet](T27-eda-v3.md)) | doing (mục 3.3 đã lên Doc; còn `docs/05`, `analyze_data.py`) | Claude (main session) | 2026-12-07 |
| T28 | Chấm test + ext37k cho 90 run v3 trên vast.ai (gộp T23.6, T23.6b, T23.11, T23.11b) ([sheet](T28-cham-test-vast.md)) | doing (đã chấm 165 run, đang ghi sổ) | Claude | 2026-12-02 |
| T29 | Course concepts into the thesis + presentation summary ([sheet](T29-khai-niem-khoa-hoc.md)) | doing (Ch.3 written to the Doc, author review) | Claude (main session) | 2026-12-04 |
| T30 | MTL RNN CafeBERT v3 hidden 256 / conv 64, chẩn đoán lệch lương ext37k ([sheet](T30-mtl-rnn-h256.md)) | doing | Claude | 2026-12-02 |
| T31 | So sánh hai bộ dữ liệu v2 (`splits/`) và v3 (`splits-sal17-11c/`): bước dựng, đầu vào, phân bố, run CafeBERT ([sheet](T31-so-sanh-v2-v3.md)) | done | Claude (main session) | 2026-12-02 |
| T32 | MTL RNN h256 / conv 64 cho PhoBERT, XLM-R, ViSoBERT, BamiBERT trên v3, chẩn đoán sau T30 ([sheet](T32-mtl-rnn-h256-4enc.md)) | doing (Đợt 31 đang chạy) | Claude | 2026-12-03 |
| T33 | Lỗ hổng che lương: 188/30.279 tin v3 còn lộ mức lương, ext37k 1/6.161 — ghi thành hạn chế trong nháp 3.2.3 ([sheet](T33-lo-che-luong.md)) | done | Claude (main session) | 2026-12-04 |
| T34 | Chốt mô hình cho đề tài (CafeBERT MTL RNN h256, v3, bỏ `disclosed`) và các việc kéo theo: probe v3, sửa Chương 1, §6.3 ([sheet](T34-chot-mo-hinh.md)) | doing (probe xong; còn sửa Doc) | Claude (main session) | 2026-12-04 |
| T35 | Sheet từng tháng: thêm một nhân viên vào doanh thu và lương ([sheet](T35-calme-nails-payroll.md)) | done | Codex (main session) | 2026-12-07 |
| T36 | Viết lại mục hàm mất mát (Doc §2.3) và xuất hình công thức ([sheet](T36-ham-mat-mat.md)) | doing (2.3 bản chỉ bằng lời đã lên Doc; chờ tác giả đánh số tiểu mục, cập nhật mục lục) | Claude (main session) | 2026-12-07 |
| T37 | Trình bày lại mục 3.2 Tiền xử lý: bỏ bảng năm bước, gom ba tiểu mục theo mục đích ([sheet](T37-trinh-bay-lai-3-2.md)) | done | Claude (main session) | 2026-12-07 |
| T38 | Làm rõ mục 3.1, chuyển chi tiết đọc tệp xuống Phụ lục B ([sheet](T38-sua-muc-3-1.md)) | done | Codex (main session) | 2026-12-07 |
| T39 | Cập nhật lời mở đầu Chương 3 ([sheet](T39-mo-dau-chuong-3.md)) | done | Codex (main session) | 2026-12-07 |
| 040 | Pull repository updates ([sheet](040-pull-code.md)) | done | Claude (main session) | 2026-12-10 |
| 041 | Kiểm tra văn Chương 3, bỏ PSI và danh sách bộ mã hóa của [14] ([sheet](041-kiem-tra-van-chuong-3.md)) | doing (chờ tác giả duyệt các điểm còn lại) | Claude (main session) | 2026-12-09 |
| 042 | Skill `dan-y` (liệt kê ý từng chương) và `viet-lai` (viết lại theo dàn ý đã sửa) ([sheet](042-skill-dan-y-viet-lai.md)) | done (chưa chạy thử) | Claude (main session) | 2026-12-09 |
| 043 | Viết lại Chương 3 theo dàn ý đã sửa, đồng bộ Doc ([sheet](043-viet-lai-chuong-3.md)) | doing (chờ tác giả làm mới mục lục Doc) | Claude (main session) | 2026-12-09 |
| 044 | Skill `tim-y` (tìm ý cho chương chưa viết) và dàn ý Chương 4 ([sheet](044-skill-tim-y-chuong-4.md)) | doing (4.8–4.10 viết lại và đã lên Doc; chờ chèn 10 hình) | Claude (main session) | 2026-12-11 |
| 045 | Kiểm tra độ chính xác Chương 4, 5 so với mã và kết quả chạy ([sheet](045-kiem-tra-chinh-xac-chuong-4-5.md)) | done (sửa 4 điểm, giữ 92) | Claude (main session) | 2026-12-10 |
| 046 | Skill `kiem-tra-trinh-bay` (lề, font, mục lục, ngắt trang bảng, hình mờ, thuật ngữ) ([sheet](046-skill-kiem-tra-trinh-bay.md)) | done (chạy 2026-12-11, chờ tác giả quyết các điểm sửa) | Claude (main session) | 2026-12-11 |
| 047 | Chấm mô hình chốt trên train cho mục 4.8.3 ([sheet](047-cham-train-bias-variance.md)) | doing (đã có số train; còn viết lại 4.8.3) | Claude (main session) | 2026-12-11 |
| 048 | Bỏ phần PHỤ LỤC khỏi Doc và repo ([sheet](048-bo-phu-luc.md)) | done | Claude (main session) | 2026-12-11 |
| 049 | Dàn ý và viết lại Chương 5 theo gợi ý tim-y, đồng bộ Doc ([sheet](049-viet-lai-chuong-5.md)) | done | Claude (main session) | 2026-12-11 |
| 050 | Viết lại mốc trần do nhãn ở 4.6, 4.8.1 và câu kéo theo ([sheet](050-tran-nhan-4-6-4-8-1.md)) | done | Claude (main session) | 2026-12-13 |
| 051 | Chia mục 5.2 Hạn chế thành bốn tiểu mục, cập nhật MỤC LỤC ([sheet](051-chia-muc-5-2.md)) | done | Claude (main session) | 2026-12-14 |
| 053 | Rút gọn 2.3.1, 2.3.2 và thêm công thức ([sheet](053-rut-gon-2-3.md)) | done (đã ghi lên Doc, đọc lại khớp repo) | Claude (main session) | 2026-12-14 |
| 054 | Rút gọn 3.2.2 chuẩn bị văn bản đầu vào ([sheet](054-rut-gon-3-2-2.md)) | done (đã ghi lên Doc, đọc lại khớp repo) | Claude (main session) | 2026-12-14 |
| 055 | Viết lại Chương 5 ngắn gọn, dễ đọc ([sheet](055-chuong-5-ngan-gon.md)) | done (đã ghi Doc, đối chiếu khớp) | Claude (main session) | 2026-12-14 |
| 052 | Skill `lap-trang-trong`: đo trang trống trong trình soạn Docs, dời/đổi cỡ hình, rút gọn đoạn khi tác giả duyệt ([sheet](052-skill-lap-trang-trong.md)) | doing | Claude (main session) | 2026-12-14 |
| 057 | Bỏ hướng IR / trần accuracy khỏi báo cáo, sửa trên bản sao rồi áp vào Doc gốc ([sheet](057-bo-ir-ban-sao.md)) | done (đã ghi Doc gốc, đồng bộ repo) | Claude (main session) | 2026-12-23 |
| 058 | Soạn sổ tay ôn bảo vệ VietJobs theo mạch trình bày, từ dễ đến khó ([sheet](058-on-bao-ve.md)) | doing | Codex (main session) | 2026-12-23 |
