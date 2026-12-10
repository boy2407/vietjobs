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
- [x] Áp Rule 15: quy định `docs/bao-cao/` và Google Doc là hai bản của cùng bản thảo, phải khớp nội dung; mục lục và §1.10 phải cùng cấu trúc
- [x] Cập nhật bản repo Chương 1 theo dữ liệu v3 và kết quả mô hình chốt
- [x] Đo riêng lỗi dev của nhóm tiêu đề “kinh doanh bất động sản” bằng dự đoán đã lưu của mô hình chốt
- [x] Bổ sung công thức Cross-Entropy cân bằng lớp và SmoothL1 có trọng số khoảng lương vào Chương 2 trong repo
- [x] Viết lại bản repo phần giải thích loss theo trình tự vấn đề → công thức → ký hiệu → tác dụng → ví dụ số; dùng số đếm và phép đo có nguồn, không đoán số khoảng lương
- [x] Cập nhật phần chữ vào Doc §2.3 và đổi số công thức ở §2.4 thành (2.11), (2.12)
- [x] Viết lại mục hàm mất mát ở repo và tính trọng số từ train v3
- [x] Tác giả duyệt và bản trình bày mới đã được cập nhật, đọc lại đối chiếu với repo
- [ ] Tác giả chèn phương trình (2.2)–(2.9) vào các ô trống trên Doc
- [x] Chèn cùng hai khối công thức vào Google Doc sau khi sao lưu trong cùng thư mục Drive
- [ ] Đồng bộ Chương 1 giữa repo và Google Doc; repo hiện có §1.2 đã đo lại/viết rõ phạm vi cùng phần kết quả và lý do chọn mô hình mới; Google Doc chưa có các cập nhật này; cần Google Docs editor connector
- [ ] Chương 3 đang được tác giả review; không chỉnh cho tới khi có yêu cầu
- [ ] Đối chiếu các chương còn lại giữa repo và Google Doc, ghi rõ chương nào đã khớp; chưa thực hiện do chưa có editor connector
- [ ] Đồng bộ `docs/bao-cao/00-index.md` với cấu trúc 5 chương hiện tại sau khi tác giả chốt phần Chương 4–5; hiện file này còn bản đồ 6 chương cũ

## Nhật ký tiến độ

- 2026-12-04 — Áp dụng sáu chỉnh sửa ký hiệu, trích dẫn và diễn giải cho mục hàm mất mát. Đọc lại Doc và so phần chữ với repo; giữ nguyên tám ô công thức và Bảng 2.2. Hai tiêu đề con vẫn là Heading 3 và đã bỏ số gõ tay; chúng chưa thuộc danh sách đánh số tự động của Doc. [Bản sao lưu](https://docs.google.com/document/d/1KBUbWM4P6crhcfLXT7IDnuBZCdvxATvJiFuOHz4rMIc/edit).

- 2026-12-04 — Tác giả duyệt bản văn xuôi. Đã [sao lưu Google Doc](https://docs.google.com/document/d/1vlHmyAA3NFROEhvMsVgkOn0nNbj--DbsbtXPzwxRwBE/edit), cập nhật Doc §2.3 và đọc lại so với repo §2.5: phần chữ và Bảng 2.2 khớp, tám ô công thức trống đúng số. Hai đề mục cấp 3 và mục lục trên Drive dùng số 2.3.1–2.3.2 theo chương hiện hành; repo dùng 2.5.1–2.5.2. Hai công thức ở mục nhãn nhiễu trên Drive nối tiếp là (2.10), (2.11). Mục lục và phần cấu trúc khóa luận trên Drive đều liệt kê năm chương theo cùng thứ tự. Còn chèn phương trình và xử lý chênh cấu trúc Chương 2 giữa hai bản.

- 2026-12-04 — Bản trình bày lại mục hàm mất mát ở repo §2.5 đã được rà theo hai skill chính xác và văn phong, chờ tác giả duyệt. Đã đọc lại bản hiện hành trên Drive: đề mục tương ứng là §2.3. Bản mới có tám công thức (2.2)–(2.9) và bảng tóm tắt. Đã khôi phục nhãn lương train v3 từ tệp gốc khớp SHA-256 trong hướng dẫn dữ liệu, đối chiếu bốn trường của 2.422 dòng dev, số đếm của 16 ngành train và 15.201 nhóm train. Chạy nguyên hàm NumPy tính trọng số trong .venv-dl: số tin theo khoảng 977/3.202/8.684/4.563/3.399/707/269; hai khoảng cực trị có trọng số 0,8991256 và 3,8098648. Nguồn: `artifacts/eda/salary-bin-weights-train-v3.json`. Bản trên Drive vẫn là phiên bản trước.

- 2026-12-04 — Đã đối chiếu phần chữ trong Doc §2.3 với repo §2.5 sau khi cập nhật. Doc có chín vị trí cho phương trình và đã đổi số hai công thức ở §2.4. Mục lục và §1.10 trong Doc cùng liệt kê năm chương theo đúng thứ tự. Số mục Chương 2 giữa hai bản còn lệch. [Bản sao lưu trước khi sửa](https://docs.google.com/document/d/1Y81rhM0TY4DyMES3lMbAjPFIAUi0im9e1FK2N3Pv6JI/edit).

- 2026-12-04 — Mở rộng Rule 15: repo và Google Doc phải phản ánh cùng một bản thảo; mọi sửa đổi cần được đối chiếu và phản chiếu, lưu dấu xung đột thay vì ghi đè bản tác giả. Chương 1 repo đã có kết quả và lý do chọn mô hình, nhưng Google Doc chưa có phần cập nhật này; chưa thể ghi lên Doc vì phiên làm việc chưa có Google Docs editor connector. Chương 3 vẫn đang được tác giả review và không chỉnh.
- 2026-12-04 — Đo lại mục 1.2 trên cả dữ liệu v3 và tệp gốc. V3: 75 tiêu đề chứa “kinh doanh bất động sản” chia thành 33/29/8/5 nhãn; 5 tiêu đề chứa “quản trị website” chia 3/2 — khớp `artifacts/eda/ch1-v3.json`. Tệp gốc sau loại trùng: 47.707 tin, tỷ lệ có lương 71,46 %, khoảng theo ngành 58,55–76,49 %, tương quan Pearson với logarit cỡ ngành 0,6097 — tính lại bằng `scripts/analyze_data.py` → `load_corpus()` và `dataset.derive_salary()`. Đã viết lại §1.2 cho dễ đọc, nêu rõ hai phạm vi; v3 chỉ chứa tin có lương nên không thể dùng để đo tỷ lệ thiếu lương. Không chạy test; Chương 3 và Google Doc không sửa.
- 2026-12-04 — Đo thêm liên hệ với lỗi mô hình trên `dev` (không dùng `test`): trong 4 tin có tiêu đề chứa “kinh doanh bất động sản”, mô hình chốt `dl-mtl-cafebert-rnn-sal17chunk-h256-s42` đoán sai 3 (75 %); 2 lỗi nhầm giữa nhóm kinh doanh và xây dựng/bất động sản. Ngoài nhóm này, mô hình sai 778/2.418 tin (32,2 %). Mẫu 4 tin quá nhỏ để kết luận nhóm này làm tăng lỗi; khoảng Wilson 95 % của tỷ lệ lỗi nhóm là 30–95 %, phép thử một phía so với tỷ lệ nền p=0,101. Kết quả là dấu hiệu cần thận trọng, không phải ước lượng ổn định hay bằng chứng nhân quả. Nguồn: `splits-sal17-11c/dev.csv` + `artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/predictions_dev.parquet`. Chưa thêm số này vào §1.2; chờ tác giả quyết có đưa ví dụ dev vào báo cáo không.
- 2026-12-04 — Thêm công thức cho CE có trọng số lớp hiệu dụng + làm mịn nhãn và SmoothL1 có trọng số theo khoảng lương vào Chương 2 của repo, theo đúng `train_mtl.py` và cấu hình mô hình chốt. Google Doc chưa sửa: quy ước `quy-uoc-viet.md` yêu cầu sao lưu trước; auto-review từ chối bản sao vì chưa xác nhận thư mục Drive đích. Metadata chỉ xác nhận tệp nằm trong một thư mục, không xác nhận quyền sở hữu/đích sao lưu. Chờ tác giả cho phép tạo bản sao vào cùng thư mục, rồi mới chèn công thức vào Doc.
- 2026-12-04 — Tác giả đồng ý tạo bản sao trong cùng thư mục Drive. Đã sao lưu thành [Báo Cáo Khoá Luận Tốt Nghiệp — sao lưu trước công thức loss 2026-12-04](https://docs.google.com/document/d/16SNo0qIOtFT_vd2XIIhrHHvqCZOwFrC7fdxvJBB96MQ/edit), rồi chèn công thức trọng số lớp hiệu dụng, Cross-Entropy có làm mịn nhãn, SmoothL1 và trọng số khoảng lương dưới hai đoạn giải thích tại §2.3 của Google Doc. Đã dùng `requiredRevisionId`; Doc xác nhận ghi thành công và đọc lại thấy đủ công thức. Nội dung tương ứng đã có trong §2.5 bản repo. Chưa sửa các phần khác; không chạy test.
- 2026-12-04 — Theo yêu cầu tác giả, trình bày lại công thức trong Doc: căn giữa 8 dòng công thức, cỡ 11 pt, thêm khoảng cách trên/dưới và in đậm 5 nhãn dẫn công thức; nội dung không đổi. Tạo bản sao lưu trong cùng thư mục trước khi định dạng: [bản sao](https://docs.google.com/document/d/1crZIHsuUYxAoUC4Aov9XmMUsdlGsuI3S9B2iUxegd6E/edit). Docs API xác nhận toàn bộ 21 cập nhật kiểu chữ/đoạn; đọc lại xác nhận các dòng công thức còn nguyên.
- 2026-12-04 — Theo yêu cầu tác giả, thử cách trình bày công thức bằng LaTeX. Công thức lớp và lương trong Google Doc đã được thay bằng hai ảnh công thức căn giữa, dễ đọc; đọc lại xác nhận hai ảnh nằm đúng sau đoạn giải thích tương ứng. Bản repo §2.5 dùng các khối `$$` LaTeX cho cùng công thức; §2.4 cũng chuyển công thức tổng loss sang khối hiển thị. Trình biên dịch Tectonic không tải được gói vì môi trường không có mạng; ảnh hiện tại được kết xuất bằng MathText với cú pháp LaTeX, không phải ảnh từ trình biên dịch LaTeX đầy đủ. Bản sao trước khi thay ảnh: [bản lưu](https://docs.google.com/document/d/156W9fUPEJ346GtMZwGJcrZ9P9GKMnKRSpMnYtoyt3t8/edit). Không chạy test.
- 2026-12-04 — Viết lại bản repo mục công thức loss theo yêu cầu mới, đối chiếu với mã và artifact v3. Trong Doc Drive phần tương ứng là §2.3; repo hiện vẫn ở §2.5 do cấu trúc Chương 2 chưa đồng bộ. Không ghi vào Doc theo yêu cầu; chờ tác giả duyệt phần chữ rồi mới phản chiếu sang Doc. Công thức Cross-Entropy, trọng số lớp, nhãn mềm, log1p, SmoothL1 và trọng số khoảng được đánh số (2.2)–(2.10), sau công thức đa nhiệm (2.1). Đếm train nhỏ nhất/lớn nhất và trọng số lớp tính từ `artifacts/eda/ch3-v3.json`. Chưa đưa ví dụ số cụ thể cho trọng số khoảng lương vì `train.csv` và phân bố 7 khoảng không có trong workspace; không dùng số dev thay cho train. Đã đối chiếu mẫu số Cross-Entropy và SmoothL1 với code; chạy hai lượt kiểm tra theo skill sẽ ghi ngay sau đây.
- 2026-12-04 — Đối chiếu mục lục thực tế trên Doc và repo theo Rule 15. Doc có công thức (2.1) trước §2.3, rồi có (2.2), (2.3) ở §2.4; vì vậy công thức mới trong §2.3 nhận số (2.2)–(2.10), hai công thức ở §2.4 cần chuyển thành (2.11), (2.12) khi tác giả chèn. Doc không được sửa. Repo và Doc còn lệch cấu trúc Chương 2 (repo §2.5, Doc §2.3; nội dung §2.4–2.5 của Doc chưa có trong repo); chờ tác giả duyệt và một lượt đồng bộ có chủ đích.
- 2026-12-04 — Kiểm tra chính xác: công thức CE, trọng số lớp hiệu dụng, nhãn mềm, SmoothL1 và trọng số khoảng khớp code/config; số đếm 118, 3.606 và trọng số 6,405/0,733 khớp `ch3-v3.json` và phép tính từ `class_weights`. Sửa mẫu số loss ngành theo trung bình có trọng số của PyTorch và mẫu số loss lương thành `|S_B|+10^-6` theo `train_mtl.py`. Kiểm tra văn phong: câu chữ theo trình tự đã yêu cầu, số kiểu Việt, không có phương pháp bị loại. Hạn chế còn lại: chưa có `train.csv`, nên không thể tính ví dụ số cho trọng số của một khoảng lương cụ thể. `git diff --check` đạt; không chạy test và không ghi vào Doc.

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
  - 3.3.3 Lương theo ngành và theo kinh nghiệm
  - 3.3.4 Tỷ lệ công bố lương theo ngành *(tệp gốc 47.707 tin)*
  - 3.3.5 Độ dài văn bản và tỷ lệ bị cắt theo từng bộ mã hóa (số đo trên train v3 trong T23)
  - 3.3.6 Từ đặc trưng của tiêu đề theo ngành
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
  - 4.8.3 Độ lệch và phương sai: dao động giữa các hạt giống và mức giảm dev từ epoch tốt nhất tới epoch cuối; định nghĩa ở 2.4.2. *(mục mới, theo T29, tác giả chọn 2026-12-10; số đo `artifacts/eda/variance-v3.json`; độ lệch train–dev `⛔`)*
- **4.9 Đánh giá trên tập dữ liệu ngoài (VietJobs-37K)** `⛔ (T23.6b, T23.11b)`
- **4.10 Thảo luận**

### Chương 5. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN
*(Dàn ý duyệt ý 2026-12-10. Gộp Ch5 "Cài đặt mã nguồn" và Ch6 "Kết luận" cũ của repo; phần mã nguồn không có chỗ trong mục lục, hệ thống ở 3.4.)*
- **5.1 Kết luận**: điều đề tài làm được và đối chiếu với năm mục tiêu ở 1.6; số trỏ về Chương 4, không chép lại bảng.
  - 5.1.1 Kết quả đạt được: một mô hình đa nhiệm CafeBERT, thân RNN 256 nút, cho cả hai bài toán; dev macro-F1 0,6425, MAE 3,480 triệu; test 0,6262 và 3,847 triệu (mục 4.7). Hơn dò tuyến tính trên cùng vectơ 0,0482 macro-F1 và 0,72 triệu MAE. Chọn trên dev theo quy tắc hòa 0,008; BamiBERT (0,6420; 3,510) tương đương. Kèm hai phát hiện: đầu RNN hơn Dense ở cả năm bộ mã hóa (+0,011–0,040 macro-F1; MAE −0,49–0,81 triệu); cắt đoạn tăng CafeBERT 0,0064, cả 5 seed. *(`metrics.json`, `metrics_test.json` của `dl-mtl-cafebert-rnn-sal17chunk-h256-s42`; `probe-cafebert-*-sal17chunk` trong `04-results.md`; ADR 0001)*
  - 5.1.2 Đối chiếu với mục tiêu: năm mục tiêu ở 1.6, mỗi mục một câu, mức đạt, một số đo, mục bằng chứng: vectơ ngữ cảnh (3.4); năm bộ mã hóa (4.4, 4.5); chọn trên dev (4.5.2); so với mốc (Bảng 4.11); test và VietJobs-37K (4.7.2, 4.9). *(mục tiêu (4) chờ điểm mở Ch5-2)*
- **5.2 Hạn chế**: mỗi hạn chế là một giới hạn đã đo, kèm số và mục gốc.
  1. Mô hình chốt và các đầu RNN chỉ một seed; Dense 5 seed có sd 0,002–0,007. *(`variance-v3.json`, ADR 0001)*
  2. Dev nhỏ: 2.422 tin; lớp nhỏ nhất 14 tin, hai lớp kế 19 tin. *(`artifacts/eda/ch3-v3.json`)*
  3. Điểm test không giữ kín hoàn toàn: mở sau khi đã xem test bản 100 nút và VietJobs-37K. *(ADR 0001, mục 4.7.2)*
  4. Trần do nhãn 0,8133, mô hình chốt cách khoảng 0,17; train có 507 nhóm tin xung đột nhãn (4,7 %); 93,9 % lỗi ở các cặp có xung đột. *(`t24-ceiling.json`; mục 4.6, 4.8.1)*
  5. Phụ thuộc tám trường phụ: bỏ khỏi dev thì MAE 3,480 → 5,046, macro-F1 0,6425 → 0,6234; VietJobs-37K MAE 5,994, R² log 0,093, bảng quy đổi 60 → 16 còn nháp. *(theo T30; mục 4.9)*
  6. Gần trùng: 11,7 % tin test gần trùng train; 280 tin dev gần trùng có macro-F1 0,4747. *(T21: `near_dup_{dev,test}-splits-sal17-11c.json`; mục 4.8.1)*
  7. Lỗi lương dồn ở đuôi cao: RMSE 7,284 (dev) → 10,911 (test), tỷ lệ sai không quá 20 % gần như giữ nguyên. *(Bảng 4.10)*
  8. Phạm vi: chỉ tin có công bố lương; bộ mã hóa đóng băng. Tệp gốc (47.707 tin) có 71,5 % tin công bố lương. *(mục 1.7)*
- **5.3 Hướng phát triển**: mỗi hướng đáp một hạn chế ở 5.2, theo thứ tự đó; không có hướng nào thiếu hạn chế đi kèm.
  1. Thêm seed cho mô hình chốt và BamiBERT. *(hạn chế 1)*
  2. Làm sạch hoặc gộp nhãn ở năm cặp ngành chồng lấn, nhắm vào trần 0,8133. *(hạn chế 4; theo T24)*
  3. Huấn luyện đầu lương lâu hơn hoặc dừng riêng từng đầu: đầu ngành đạt đỉnh epoch 19, đầu lương còn cải thiện ở epoch 78/80. *(`metrics.json`: `best_epoch` 19, `best_epoch_sal` 78)*
  4. Chịu được đầu vào thiếu trường phụ (huấn luyện cả trên tin chỉ ba cột chính). *(hạn chế 5; theo T30)*
  5. Tinh chỉnh bộ mã hóa. *(hạn chế 8)*
  6. Duyệt bảng quy đổi 60 → 16 rồi chấm lại VietJobs-37K. *(hạn chế 5; chờ điểm mở Ch5-3)*
  7. Hệ thống demo cho người dùng cuối. *(CBHD, tab "Tuần 5"; chờ điểm mở Ch5-4)*

Thất bại không kể lại ở chương này, đã có ở Chương 4: nhãn mềm, SCE, GCE (Bảng 4.9); lần chạy lương dừng ở epoch 53 (4.5.1).

**Bảng và hình của Chương 5**: Bảng 5.1 đối chiếu năm mục tiêu với kết quả (5.1.2, bảng mới, số từ Bảng 4.6–4.11). Không có hình.

**Điểm mở Chương 5**
1. §1.9 trên Doc đưa điểm VietJobs-37K vào "đóng góp"; dàn ý xếp nó ở hạn chế 5 (quy ước: chỉ để nêu giới hạn). Sửa §1.9 cho khớp?
2. Mục tiêu (4) ở 1.6 ghi "đầu Dense trên cùng vectơ", Bảng 4.11 so với dò tuyến tính. Sửa câu mục tiêu?
3. Giữ hướng 6 (bảng quy đổi 60 → 16)?
4. Demo `vietjobs-demo/` chạy mô hình cũ `dl-mtl-cafe-rnn-a5-s42` trên bộ chia cũ, chỉ vào được 5.3. Giữ hướng 7?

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
| 2026-12-04 | Codex | Thêm Rule 15 để mục lục và Chương 1 §1.10 luôn được kiểm tra cùng nhau khi cấu trúc còn thay đổi. Đồng bộ bản repo Chương 1 với Doc và kết quả chốt CafeBERT MTL RNN h256; Chương 3 giữ nguyên theo yêu cầu tác giả. Phần ghi kết quả/lý do chọn trong Google Doc còn chờ editor connector. |

| 2026-12-07 | Codex | T38: sửa riêng §3.1 trong Doc và repo; chi tiết mã băm/đọc tệp chuyển sang Phụ lục B. Đã đọc lại nội dung. Mục lục Doc và §1.10 khớp năm chương; thân Ch4 còn trống, Ch5 chưa có. Repo Ch1 vẫn §1.9/tên Ch3 cũ; chưa sửa ngoài phạm vi. Xem tasks/T38-sua-muc-3-1.md. |
| 2026-12-10 | Claude | Chương 5: tìm ý (/tim-y) rồi dàn ý (/dan-y), tác giả duyệt ý. Mục lục Doc đọc lại, không đổi: 5 chương, Ch5 = 5.1.1, 5.1.2, 5.2, 5.3. Ch5 và Ch6 cũ của repo gộp làm một; phần mã nguồn cũ không đưa vào. Dàn ý ghi ở mục Chương 5 bên trên, kèm 4 điểm mở. Chưa viết nháp, chưa ghi Doc |
| 2026-12-10 | Claude | Nháp Chương 5 viết vào `docs/bao-cao/06-chuong-5-he-thong.md` theo dàn ý (thay nội dung mã nguồn cũ). Điểm mở xử lý tạm: VietJobs-37K ở hạn chế; mục tiêu (4) đáp cả đầu Dense và dò tuyến tính; giữ hướng 6; bỏ hướng 7 (demo). Thêm vào hạn chế gần trùng: MAE toàn dev 3,480 thấp hơn phần sạch 3,703 (T21). Chưa chạy /kiem-tra-van, /kiem-tra-chinh-xac; chưa ghi Doc |
| 2026-12-10 | Claude | Viết lại câu lý do chọn mô hình cho dễ hiểu (CafeBERT cao nhất trong năm mô hình đa nhiệm; 0,008 chỉ để chọn đa nhiệm thay hai đơn nhiệm; BamiBERT là phương án thay thế vì sát nhất) ở repo Ch1 §1.8, repo Ch5 §5.1.1 và Doc §4.5.2 (`replaceAllText`, 1 chỗ, đọc lại khớp). Doc §1.9 không có câu này. Repo Ch4 chưa có bản §4.5.2 trên dữ liệu hiện tại để sửa |
| 2026-12-10 | Claude | Theo tác giả: §5.2 bỏ ba hạn chế (test không giữ kín, trần nhãn, dev nhỏ) và viết lại theo đặc điểm dữ liệu ở 3.2–3.3: nhóm nghề khác (F1 dev 0,158, tính từ `predictions_dev.parquet`; hai lớp nhỏ nhất vẫn 0,698 và 0,732), ngành lớn gần nhau, đuôi lương, trường phụ, chỉ tin công bố lương, che lương sót 0,62 %, gần trùng. Bỏ luôn hạn chế một seed và đóng băng; §5.3 còn 6 hướng, mỗi hướng một hạn chế. Dàn ý Ch5 ở trên chưa cập nhật theo |
| 2026-12-10 | Claude | Doc §4.8.1: thêm Bảng 4.13 "F1 của từng ngành của mô hình chốt (dev, 2.422 tin)" sau đoạn gần trùng, kèm một câu dẫn và một đoạn đọc bảng; định dạng chép theo Bảng 4.12. F1 tính từ `predictions_dev.parquet`, trung bình 16 lớp khớp 0,6425. Ghi bằng ba lệnh batchUpdate có `requiredRevisionId`, đọc lại khớp. Lỡ tạo bản sao lưu `1z-JW8BCQRbqudRKMnJvaiKaF8xxn2wnKF4MdTkD2Y0Y` (quy ước không cần), đã chuyển vào thùng rác theo tác giả. Repo Ch5 trỏ về Bảng 4.13. Repo Ch4 chưa có §4.8.1 bản hiện tại nên chưa thêm. Danh mục bảng: tác giả làm mới trên Doc |
| 2026-12-10 | Claude | Theo tác giả: bỏ chữ "nút". Lớp Dense dùng "nơ-ron", RNN dùng "kích thước ẩn (hidden size)"; tiêu đề Bảng 4.8 ghi "hidden 100/256". Thêm định nghĩa nơ-ron ở 2.2.1 và trạng thái ẩn, kích thước ẩn ở 2.2.2. Sửa luôn câu sai ở 4.2.2 "Cỡ lớn chỉ dùng cho mô hình chốt" thành dùng cho năm mô hình đa nhiệm ở hai cột phải Bảng 4.8. Doc: 21 `replaceAllText`, mỗi chuỗi 1 chỗ, đọc lại còn 0 chữ "nút". Repo: Ch2 (§2.4.1, cấu trúc repo còn lệch Doc), Ch3 §3.4.1, Ch5 §5.1.1; repo Ch2 chưa có câu "trí nhớ" nên chưa thêm định nghĩa kích thước ẩn |
| 2026-12-10 | Claude | /kiem-tra-van Chương 5: Doc chưa có thân Ch5, kiểm bản repo đối chiếu Doc. Áp 9 sửa vào repo: tách câu mô tả mô hình 5.1.1; "hai lớp nhỏ nhất sau nhóm nghề khác"; bỏ vế "với trọng số lớp" (chưa có lần chạy bỏ trọng số để so); hạ các câu suy luận ("cho thấy"); 3.2.1 "không bỏ tin gần trùng"; Bảng 5.1 gọn, mỗi ô một kết quả. Bỏ vế MAE phần dev sạch 3,703 vì Chương 4 chưa có số này. Kiểm lại: đạt. Còn chờ tác giả: mục lục Doc thiếu dòng 3.3.4 "Tỷ lệ công bố lương theo ngành" (thân Doc có 6 tiểu mục 3.3); §4.8.3 "Độ lệch và phương sai" mới có tiêu đề; ghi Ch5 lên Doc |
| 2026-12-10 | Claude | Ghi Chương 5 lên Doc, trước "TÀI LIỆU THAM KHẢO": đề mục chữ số như Ch4 (H1 ngắt trang, H2 thụt 18/36, H3 thụt 36/54 có tab), 7 hạn chế và 6 hướng có cụm đầu in đậm, Bảng 5.1 định dạng như Bảng 4.12 (viền 0,75, hàng tiêu đề xám, tổng rộng 451 pt). Ba lệnh batchUpdate có `requiredRevisionId`. Đọc lại: 35/35 đoạn và dòng bảng khớp bản repo `06-chuong-5-he-thong.md` (trừ khối nguồn số liệu và điều hướng, chỉ có ở repo). Mục lục Doc đã có đủ đề mục Ch5; danh mục bảng cần tác giả làm mới |
| 2026-12-10 | Claude | Mục lục Doc: thêm dòng "3.3.4. Tỷ lệ công bố lương theo ngành", đổi số độ dài văn bản thành 3.3.5 và từ đặc trưng thành 3.3.6 (đọc lại khớp thân Doc; mọi "mục 3.3.x" trong Doc trỏ đúng). Repo Ch3: thêm §3.3.4 chép từ Doc, đánh lại số 3.3.5, 3.3.6, đoạn mở §3.3 chép theo Doc. Khung Ch3 ở trên cập nhật theo |
| 2026-12-10 | Claude | /kiem-tra-chinh-xac Chương 5: 42 khẳng định, 40 khớp, 2 bị nêu. Dòng (2) Bảng 5.1 giữ nguyên theo tác giả (đúng với macro-F1). Sửa số 29 trên Doc và repo: "năm cặp nhầm nhiều nhất" → "năm cặp có nhiều tin xung đột nhãn nhất trong train" (năm cặp của Bảng 4.12 chọn theo số nhóm xung đột, `scripts/t24_pairs.py`; năm cặp nhầm nhiều nhất thật có 275 lỗi, 35,2 %). Chú thích Bảng 4.12 trên Doc vẫn ghi "bị nhầm nhiều nhất", chưa sửa |
| 2026-12-10 | Claude | Theo tác giả: chú thích Bảng 4.12 trên Doc đổi thành "Năm cặp ngành có nhiều nhóm tin xung đột nhãn nhất trong train và số lỗi của cặp đó trên dev"; đọc lại khớp. Repo Ch4 chưa có bảng này |
