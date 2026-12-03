# T25 — Sắp lại mục lục khóa luận theo ghi chú đỏ, viết lại theo lược đồ v3

**Mục tiêu.** Dựng khung mục lục mới cho Google Doc khóa luận (`18Dee72OQjqRkTHYu-vMBZmSZ1FKdpAOzrM3lQlo3pTw`)
theo 14 ghi chú đỏ của tác giả, và viết lại toàn bộ số liệu theo `splits-sal17-11c` (v3).
Bước hiện tại: **chỉ khung + ý chính từng mục**. Tác giả review xong mới viết nội dung.
Quyết định chốt trong phiên grilling 2026-11-27 (Q1–Q21): sửa thẳng Google Doc (bản markdown
`docs/bao-cao/` cũ hơn), sao lưu Doc trước, sửa từng chương và dừng cho tác giả review sau mỗi chương.

## Checklist

- [x] Đọc 14 ghi chú đỏ trong mục lục (`gws docs documents get`)
- [x] Khung mục lục + ý từng mục (bên dưới)
- [ ] Tác giả review khung và trả lời 4 điểm mở
- [x] Sao lưu Doc (`gws drive files copy`)
- [ ] Sửa Ch1 → Ch2 → Ch3 → Ch4 → Ch5 trên Doc, mỗi chương dừng cho tác giả review
- [ ] Task riêng: đồng bộ `docs/bao-cao/` với Doc

## Khung

### Chương 1. TỔNG QUAN
- **1.1 Bối cảnh thị trường tuyển dụng trực tuyến ở Việt Nam**: tin đăng tự do, không có chuẩn chung. Người tìm việc cần biết hai thứ là ngành nào và lương bao nhiêu. *(giữ nội dung cũ)*
- **1.2 Vấn đề nhãn ngành nghề nhiễu và tin không công bố lương**: ba vấn đề là nhãn không nhất quán, 28,5 % tin không công bố lương (tệp gốc) và việc thiếu lương không ngẫu nhiên. *(giữ)*
- **1.3 Mô tả bài toán** *(gộp 2.1 cũ + 1.3 cũ)*
  - 1.3.1 Phân loại văn bản tin tuyển dụng: phân loại đa lớp 16 nhóm. Đặc thù: nhãn do người đăng tự chọn, lệch lớp.
  - 1.3.2 Ước lượng mức lương từ văn bản: hồi quy trên `log1p(lương trung điểm)`, phân bố lệch phải.
  - 1.3.3 Đầu vào: **11 cột** (3 cột văn bản chính + 8 trường phụ ghép vào), số lương bị che.
  - 1.3.4 Đầu ra: một trong 16 nhóm (đo bằng macro-F1) và lương triệu đồng/tháng (MAE, R² log).
  - 1.3.5 Ví dụ minh họa: tin "Nhân viên kinh doanh bất động sản". *(giữ, kiểm lại số trên v3)*
- **1.4 Các công trình liên quan** *(chuyển từ 2.2)*
  - 1.4.1 Các nghiên cứu trên thế giới: `✍️ CẦN VIẾT TAY`, chờ tác giả đưa bài đã đọc.
  - 1.4.2 Các nghiên cứu trong nước: Phạm Dinh và cs. [13] (bộ VietJobs, LLM), Tran, Vo và Luu [14] (BiGRU‖BiLSTM→CNN). Bảng 1.1 hệ thống hóa.
- **1.5 Những thách thức của đề tài**: lệch lớp; nhãn nhiễu và 5 cặp lớp chồng lấn (T24); lương lệch phải với đuôi dài.
- **1.6 Mục tiêu của đề tài**
- **1.7 Đối tượng và phạm vi nghiên cứu**: phạm vi dữ liệu v3, bộ mã hóa đóng băng.
- **1.8 Phương pháp nghiên cứu**: quy trình 2 giai đoạn (Dense → RNN/MTL). Chọn trên dev, test chấm một lần.
- **1.9 Những đóng góp của đề tài**: viết lại theo số v3. Mô hình chốt `⛔ (T23.8–T23.10)`.
- **1.10 Cấu trúc khóa luận**: 5 chương.

### Chương 2. CƠ SỞ LÝ THUYẾT
- **2.1 Biểu diễn văn bản bằng mô hình ngôn ngữ tiền huấn luyện**: BERT/Transformer; chiến lược đóng băng + lưu vectơ; gộp `last4`.
  - 2.1.1 PhoBERT: cần tách từ, giới hạn 256 token.
  - 2.1.2 CafeBERT: nền XLM-R large, 512 token, không cần tách từ.
  - 2.1.3 Các bộ mã hóa đối chiếu: ViSoBERT, XLM-R, BamiBERT (1024 token).
  - 2.1.4 **Xử lý tin dài: cắt bỏ và cắt đoạn** *(mục mới, theo T23.5c)*: chia tin dài thành các đoạn rồi lấy trung bình hoặc nối token.
- **2.2 Các kiến trúc đầu mạng**
  - 2.2.1 Mạng kết nối đầy đủ (Dense)
  - 2.2.2 BiGRU, BiLSTM và CNN
  - 2.2.3 Học đa nhiệm
- **2.3 Hàm mất mát cho dữ liệu lệch lớp và lương lệch phải**: CE + trọng số lớp hiệu dụng (β 0,999) + làm mịn nhãn 0,05; SmoothL1 β 0,1 + trọng số mẫu; α = 5.
- **2.4 Xử lý nhãn nhiễu** *(mục mới, theo T24)*: soft label, SCE, GCE, logit adjustment (tác giả đưa SCE, GCE trở lại 2026-12-03). Chỉ lý thuyết; kết quả và lý do không chọn nằm ở 3.2.2.
- **2.5 Đánh giá và chẩn đoán mô hình** *(thêm 2026-12-02, T29, tác giả chọn)*: 2.5.1 mốc so sánh (đối chứng, sai số Bayes; không có hiệu năng con người vì không đo); 2.5.2 độ lệch và phương sai, công thức (2.1)–(2.2); 2.5.3 phân tích lỗi, nhãn sai, lệch dữ liệu; 2.5.4 trực giao hóa. Chỉ lý thuyết; độ đo vẫn ở 4.1. Đã viết trên Doc.

### Chương 3. DỮ LIỆU VÀ HỆ THỐNG ĐỀ XUẤT
- **3.1 Nguồn dữ liệu và kiểm toán dữ liệu**: VietJobs.csv có 48.092 tin, 18 cột, sha256 ghi trong manifest. Bảng nhóm trường.
- **3.2 Tiền xử lý dữ liệu** *(gộp 3.2–3.4 cũ + 4.2 cũ)*
  - 3.2.1 Loại trùng lặp và sửa nhãn lương (hai tầng xử lý trùng, bốn phép sửa lương).
  - 3.2.2 Lọc cho lược đồ v3: chỉ giữ tin có công bố lương; loại xung đột nhãn theo 17 cột trước khi chia.
  - 3.2.3 Cơ chế chống rò rỉ: che số lương, cột `*_masked`, cache tách theo họ.
  - 3.2.4 Tiền xử lý tiếng Việt: NFC → dấu thanh → viết tắt → che lương → tách từ (chỉ PhoBERT) → ghép 11 cột.
  - 3.2.5 Phân chia tập dữ liệu: 8:2 rồi 9:1, seed 20260826, ra 21.801 / 2.422 / 6.056 tin.
- **3.3 Phân tích khám phá dữ liệu** *(đo trên tệp gốc 47.707 tin, Rule 8)*
  - 3.3.1 Độ lệch lớp
  - 3.3.2 Phân bố mức lương
  - 3.3.3 Tỷ lệ công bố lương
  - 3.3.4 Độ dài văn bản và tỷ lệ bị cắt theo từng bộ mã hóa (số đo trên train v3 trong T23)
- **3.4 Mô tả hệ thống** *(mục mới, ghi chú "rõ, kế thừa và cải tiến")*
  - 3.4.1 Kiến trúc tổng thể: tin thô → tiền xử lý → bộ mã hóa đóng băng → đầu mạng → hai đầu ra (Hình 4.2 cũ chuyển về đây).
  - 3.4.2 Phần kế thừa: các bộ mã hóa tiền huấn luyện; đầu BiGRU‖BiLSTM→CNN của [14].
  - 3.4.3 Phần cải tiến: đa nhiệm ngành + lương; che lương chống rò rỉ; cắt đoạn cho tin dài; hàm mất mát cho lệch lớp và lương lệch; so sánh 5 bộ mã hóa trên cùng cấu hình. Bảng hai cột kế thừa / cải tiến.

*(Đánh số: ghi chú đỏ ghi "3.6", nhưng sau khi gộp 3.2–3.4 thì mục mô tả hệ thống thành 3.4.)*

### Chương 4. CÀI ĐẶT THỬ NGHIỆM VÀ KẾT QUẢ
- **4.1 Độ đo đánh giá**: macro-F1, `f1_macro_no_junk`, accuracy; MAE, RMSE, R² log. Quy tắc so sánh hai mô hình; chênh dưới 0,005 coi là ngang.
- **4.2 Thiết lập tham số** *(4.4 cũ, chỉ dạng bảng)*: bộ tham số chung lr 3e-4, wd 0,01, dropout 0,3, 80 epoch, patience 12.
  - 4.2.1 Đầu Dense (hidden 256)
  - 4.2.2 Đầu RNN (h=100, c=50)
  - 4.2.3 Mô hình đa nhiệm (α = 5)
- **4.3 Môi trường thực nghiệm**: Mac cpu cho Dense (Rule 13); RTX 5060 / vast cho RNN; phiên bản thư viện. *(không mô tả mã nguồn)*
- **4.4 Giai đoạn 1: đầu Dense trên năm bộ mã hóa**
  - 4.4.1 Phân loại (5 hạt giống, mean ± sd)
  - 4.4.2 Ước lượng lương
  - 4.4.3 Đa nhiệm Dense
  - 4.4.4 Cắt bỏ và cắt đoạn (T23.5c)
  - → **Lý do chọn**: chọn cắt đoạn làm cấu hình chính; tìm các bộ mã hóa dẫn đầu.
- **4.5 Giai đoạn 2: đầu RNN và đa nhiệm RNN**
  - 4.5.1 RNN đơn nhiệm (5 bộ mã hóa `⛔ XLM-R, ViSoBERT`)
  - 4.5.2 Đa nhiệm RNN
  - → **Lý do chọn mô hình chốt** `⛔`, theo quy tắc Q17.
- **4.6 Thử nghiệm xử lý nhãn nhiễu (T24)**: base / soft / SCE / GCE / logit adjustment. Từ 2026-12-03 kết quả đã viết ở 3.2.2 theo tác giả; mục này còn cần hay không do tác giả quyết. Thử trên CafeBERT Dense, cùng dữ liệu v3 với mô hình chốt; không biến thể nào đạt mức +0,01 nên không đưa lên mô hình chốt RNN đa nhiệm (tác giả chốt 2026-12-03; vẫn báo cáo kết quả không đạt).
- **4.7 Kết quả end to end của mô hình chốt** *(5.4 cũ)*
  - 4.7.1 Kết quả trên dev
  - 4.7.2 Kết quả trên test `⛔ (T23.11)`
  - 4.7.3 Đối chiếu với các mốc cơ sở (mốc không dùng mô hình + dò tuyến tính trên v3, `⛔` nếu chưa đo trên v3)
  - 4.7.4 Ba tin minh họa từ `predictions_dev.parquet`: một tin đúng, một tin nhầm sang lớp chồng lấn, một tin lệch lương.
- **4.8 Phân tích lỗi**
  - 4.8.1 Lỗi phân loại: ma trận nhầm lẫn; 5 cặp lớp chồng lấn; trần nhãn ≈ 0,81 (đo trên train)
  - 4.8.2 Lỗi ước lượng lương theo khoảng lương
- **4.9 Đánh giá trên tập dữ liệu ngoài (VietJobs-37K)** `⛔ (T23.6b, T23.11b)`
- **4.10 Thảo luận**

### Chương 5. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN
- 5.1 Kết luận: 5.1.1 Kết quả đạt được, 5.1.2 Đối chiếu với mục tiêu
- 5.2 Hạn chế (dev nhỏ; RNN chỉ một seed; trần nhãn)
- 5.3 Hướng phát triển (tinh chỉnh bộ mã hóa, …)

### TÀI LIỆU THAM KHẢO · PHỤ LỤC A (16 nhóm ngành) · PHỤ LỤC B (lệnh tái lập)

## Điểm mở chờ tác giả

1. Mục 3.2.2 và 3.2.5 (lọc và chia dữ liệu cho v3) đặt ở Ch3 có hợp lý không?
2. Hai mục lý thuyết mới 2.1.4 (cắt đoạn) và 2.4 (hàm mất mát chống nhãn nhiễu): có giữ không?
3. Mục 4.6 (T24, không biến thể nào đạt) có giữ trong khóa luận không?
4. Mốc cơ sở trên v3 (mục 4.7.3) chưa chắc đã đo, cần kiểm tra trước khi viết.

## Log

| Date | Who | What |
|---|---|---|
| 2026-11-27 | Claude | Grilling Q1–Q21 xong; khung mục lục v3 được dựng; chờ tác giả review |
| 2026-11-27 | Claude | Sao lưu Doc thành `1WwH4Sz__1r0H90dqCpm_a9jw5rrLNBCjXz35s808iVQ`; khung ghi vào tab mới "Khung mục lục v3" (`t.fxn9b7uev9d`) của Doc; Tab 1 không đổi (252 phần tử) |
| 2026-11-27 | Claude | Đọc toàn văn SMTCE (PACLIC 2022, tr. 282–291): ủng hộ chọn họ BERT và so đơn ngữ/đa ngữ; không có so sánh với TF-IDF/word2vec, không đóng băng. Viết bản nháp Chương 1 vào tab mới "Chương 1 (v3)" (`t.194kk4aokzqe`); SMTCE trích là [19], chưa thêm vào danh mục tài liệu tham khảo |
| 2026-11-27 | Claude | Viết Chương 1 v3 thẳng vào Tab 1 (giữ đánh số tự động): đổi 1.3 thành "Mô tả bài toán" và thêm 2 mục con từ 2.1 cũ; thêm 1.4 "Các công trình liên quan" cùng Bảng 1.1 (thêm SMTCE [19]); viết lại thách thức, mục tiêu, phạm vi, phương pháp, đóng góp, cấu trúc theo v3; xóa 2.1 và 2.2 cũ khỏi Ch2. Chạy thử trên bản sao trước (đã bỏ thùng rác). Còn lại: tác giả bấm Tab hạ cấp 2 tiêu đề trong 1.4; cập nhật mục lục và danh mục bảng; thêm [19] vào tài liệu tham khảo |
| 2026-11-27 | Claude | Theo yêu cầu tác giả: bản sao lưu 1WwH… và 2 bản sao thử đã chuyển vào thùng rác Drive; đã xóa 2 tab nháp "Khung mục lục v3" và "Chương 1 (v3)". Doc gốc chỉ còn Tab 1 |
| 2026-11-27 | Claude | Mục lục tự động cũ (kèm các ghi chú đỏ) đã thay bằng mục lục dạng chữ theo khung v3, đủ 5 chương, không có số trang (thử trên bản sao trước, bản sao đã vào thùng rác). Ghi chú đỏ cho Ch2–5 vẫn còn trong sheet này. Khi viết xong, tác giả chèn lại mục lục tự động |
| 2026-11-30 | Claude | Đọc lại Tab 1 (334 phần tử): Ch1 v3 xong (1.4.1/1.4.2 vẫn H2); tiêu đề Ch2 đã khớp khung, thiếu 2.1.4 và 2.4; Ch3 còn cấu trúc cũ. Tác giả xác nhận đã chủ động bỏ Ch4, Ch5, Tài liệu tham khảo, Phụ lục A khỏi thân Doc. Chưa sửa gì |
| 2026-12-01 | Claude | Kiểm Ch1 trên Doc, sửa 4 điểm (thử trên bản sao, bản sao đã vào thùng rác): trần "khoảng 0,81" → 0,8133 (gom 3 cột chính, T24) ở 1.5 và 1.9; bỏ vế "chấm trên test một lần" ở 1.8 (chưa có số test, Rule 11); bỏ câu "không nhóm tin đăng lại nào nằm ở hai tập" ở 1.9 (không có nguồn); thêm [19] SMTCE vào `docs/bao-cao/08-tai-lieu-tham-khao.md` (ACL Anthology 2022.paclic-1.31). Còn mở: Rule 8 mới — giữ số tệp gốc 47.707 ở Ch1 hay đo lại trên v3 |
| 2026-12-02 | Claude | Theo tác giả: Ch1 dùng số trên dữ liệu sạch v3 (30.279 tin). Đổi trên Doc (thử trên bản sao trước): ví dụ "kinh doanh bất động sản" 98/43/38 → 75/33/29; lệch lớp 25,5 → 28,9 lần; lớp lớn nhất 8.213 → 5.286; skew lương 11,90 → 12,15; tỷ lệ khoảng lương 92,9 → 93,0 %; eta² 3,2 % không đổi. Giữ phạm vi tệp gốc cho tỷ lệ công bố lương (71,5 %, 58,6–76,5 %) vì v3 chỉ có tin có lương. Nguồn: `artifacts/eda/ch1-v3.json` (đo tạm, chờ T27 sinh `summary.json` v3) |
| 2026-12-02 | Claude | Ch1 mục 1.9: số Dense CafeBERT 0,6231 ± 0,0047 (cắt bỏ) → 0,6296 ± 0,0023 (cắt đoạn, cấu hình chính), tính từ `artifacts/dl-cat-cafebert-dense-sal17chunk-s42..46/metrics.json`. Ghi chú: `splits-sal17-11c/manifest.json` còn số dòng lược đồ cũ, không dùng làm nguồn |
