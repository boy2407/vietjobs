# Dàn ý Chương 5. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

Nguồn: Google Doc, revisionId AHj4eMRaMPnS1lZOC-qgYVkvtJj5B_BQqjFrxGn42vkumJbXC22vEhgh-8tVNwNcXlgXdbkF62mgRcZVd84ypzYPhopa6C9HesSJwOEEJuk, đọc ngày 2026-12-11 (bản gốc: chuong-5.goc.txt). Chương đã có chữ trên Doc: các ý "- [..]" lấy từ chữ đó; các dòng "> Gợi ý (tim-y)" là ý tìm trong repo mà chương chưa có, kèm nguồn.

Cách sửa:
- Xóa một dòng ý để bỏ ý đó. Thêm một dòng "- " để thêm ý (không cần mã).
- Kéo dòng lên xuống để đổi thứ tự; kéo sang mục khác để chuyển mục.
- Sửa câu của một ý để đổi nội dung ý đó.
- Ghi dưới đề mục "> Hướng: ..." để đổi cách viết cả mục (gọn hơn, thêm ví dụ, đổi giọng...).
- Ghi dưới một ý "  > ..." để ghi chú riêng cho ý đó.
- Sửa dòng đề mục để đổi tên mục; thêm dòng "## ..." để thêm mục.
- Muốn dùng một dòng "> Gợi ý (tim-y)" thì chép nó thành một dòng "- " ở chỗ muốn đặt; để nguyên thì bị bỏ qua.

Quy ước trong file này: "mô hình chốt" là `dl-mtl-cafebert-rnn-sal17chunk-h256-s42`; "MC/" là `artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/`. Các số trong chương trích lại số của Chương 3, 4; nguồn ghi theo mục được trích và tệp đứng sau mục đó.

> Hướng chung:
> Không bao giờ ghi lại (tác giả đã bỏ): cụm từ "hạt giống" và số hạt giống (42, 42–46); hạt giống 20260826; nhóm tin giống nhau trên 11 cột nhưng khác nhãn (507 nhóm / 1.034 tin); mốc luôn đoán lớp lớn nhất (ở Chương 3); epoch tốt nhất của từng đầu ra (ở Chương 3).

## Mở đầu chương
> Hướng:
- [5.0-1] Chương tóm tắt việc đã làm, đối chiếu với năm mục tiêu ở mục 1.6, nêu các giới hạn đã đo được và các hướng làm tiếp.

## 5.1. Kết luận
> Hướng:
### 5.1.1. Kết quả đạt được
> Hướng:
- [5.1.1-1] Đề tài xây dựng một mô hình học sâu làm cả hai bài toán: phân loại tin vào 16 nhóm ngành và ước lượng mức lương.
- [5.1.1-2] Mô hình lấy vectơ từ CafeBERT giữ đóng băng, qua thân RNN dùng chung kích thước ẩn 256, rồi tách hai đầu ra ngành và lương — nguồn: MC/config.json
- [5.1.1-3] Dev: macro-F1 0,6425, MAE 3,480 triệu; test: 0,6262 và 3,847 triệu (Bảng 4.10) — nguồn: MC/metrics.json, MC/metrics_test.json
- [5.1.1-4] Mô hình chọn bằng điểm dev: trong năm mô hình đa nhiệm cùng cấu hình, CafeBERT cao nhất ở cả hai bài toán — nguồn: docs/adr/0001-mo-hinh-chot.md
- [5.1.1-5] Đơn nhiệm tốt nhất gần bằng nhưng cần hai mô hình; chênh dưới 0,008 macro-F1 coi là hòa nên chọn một mô hình đa nhiệm cho gọn — nguồn: docs/adr/0001-mo-hinh-chot.md
- [5.1.1-6] BamiBERT sát nhất (0,6420; 3,510 triệu), ghi là phương án thay thế (mục 4.5.2) — nguồn: docs/adr/0001-mo-hinh-chot.md
- [5.1.1-7] So với các mốc trên dev (Bảng 4.11): luôn đoán lớp lớn nhất 0,0203; luôn đoán trung vị lương 5,586 triệu; dò tuyến tính trên vectơ CafeBERT 0,5943 và 4,20 triệu — nguồn: artifacts/eda/summary.json (floors), docs/04-results.md (probe-cafebert-*-sal17chunk)
- [5.1.1-8] Mô hình chốt hơn dò tuyến tính 0,0482 macro-F1 và giảm MAE 0,72 triệu, nên đầu mạng phi tuyến đọc thêm được thông tin mô hình tuyến tính không lấy được — nguồn: Bảng 4.11
- [5.1.1-9] Thiết kế thứ nhất được ủng hộ: đầu RNN hơn đầu Dense ở cả năm bộ mã hóa, +0,011–0,040 macro-F1, giảm MAE 0,49–0,81 triệu (Bảng 4.7) — nguồn: sal17 rows trong docs/04-results.md
- [5.1.1-10] Thiết kế thứ hai: chia tin dài thành đoạn thay vì cắt giúp CafeBERT tăng 0,0064 macro-F1, cả 5 lần chạy đều tăng (Bảng 4.6) — nguồn: sal17 rows trong docs/04-results.md
> Gợi ý (tim-y): Chẩn đoán lỗi cho thấy bài toán ngành bị giới hạn chủ yếu bởi độ lệch (thiếu 0,1157 so với trần 0,8133 ngay trên train, gấp đôi khoảng train–dev 0,0550), còn bài toán lương bị giới hạn chủ yếu bởi phương sai (MAE train 1,051, dev 3,480 triệu) (mục 4.8.1) — nguồn: MC/metrics_train.json, artifacts/eda/t24-ceiling.json
### 5.1.2. Đối chiếu với mục tiêu
> Hướng:
- [5.1.2-1] [Bảng 5.1] Đối chiếu năm mục tiêu ở mục 1.6 với mức đạt, kết quả chính và mục: (1) vectơ ngữ cảnh — năm bộ mã hóa đóng băng (3.4); (2) so sánh năm bộ mã hóa — CafeBERT cao nhất với cả Dense và RNN (4.4, 4.5); (3) thử Dense, RNN, đa nhiệm, chọn trên dev — đa nhiệm CafeBERT thân RNN (4.5.2); (4) đối chiếu mốc không mô hình và đầu Dense — hơn cả hai, hơn Dense CafeBERT 0,0129 macro-F1 (4.5.1, 4.7.3); (5) đánh giá trên test và VietJobs-37K — 0,6262 và 0,6291 (4.7.2, 4.9). Cả năm "Đạt".
- [5.1.2-2] Cả năm mục tiêu đều đạt; riêng (5), kết quả VietJobs-37K cho thấy giới hạn của mô hình hơn là xác nhận nó (mục 5.2).

## 5.2. Hạn chế
> Hướng:
- [5.2-1] Các hạn chế đi từ đặc điểm dữ liệu đã phân tích ở mục 3.2, 3.3; mỗi hạn chế nêu đặc điểm và ảnh hưởng đo được lên mô hình.
- [5.2-2] Nhóm nghề khác gần như không học được: lớp lớn nhất gấp 28,9 lần lớp nhỏ nhất (3.3.1) nhưng cỡ lớp không quyết định lớp học kém — nguồn: mục 3.3.1 (artifacts/eda/)
- [5.2-3] Hai lớp nhỏ nhất sau nhóm nghề khác (nông nghiệp – năng lượng – môi trường; ngôn ngữ – dịch thuật) vẫn đạt F1 0,698 và 0,732; nhóm nghề khác chỉ 0,158 (Bảng 4.12) — nguồn: MC/metrics.json
- [5.2-4] Nhóm nghề khác không có từ đặc trưng nào trong tiêu đề (3.3.6), tức các tin không có nội dung chung; riêng lớp này kéo macro-F1 dev từ 0,6764 xuống 0,6425 — nguồn: MC/metrics.json (f1_macro_no_junk)
- [5.2-5] Các ngành lớn gần nhau về nội dung: bốn ngành du lịch, kinh doanh, sản xuất, logistics đều có "nhân viên" ở đầu danh sách từ đặc trưng; từ riêng của du lịch – nhà hàng là từ bán hàng (3.3.6) — nguồn: mục 3.3.6
- [5.2-6] Lỗi dồn vào cặp ngành gần nhau: cặp du lịch – nhà hàng và kinh doanh – bán hàng có 105 lỗi dev; năm cặp xung đột nhãn nhiều nhất trong train chiếm 32,8 % số lỗi (Bảng 4.13) — nguồn: MC/predictions_dev.parquet
- [5.2-7] Lương có đuôi dài và nhãn có thể sai đơn vị: 1.948 tin cao bất thường theo IQR; 13 tin trên 200 triệu và 115 tin dưới 2 triệu (3.3.2); đề tài giữ nguyên các tin này — nguồn: mục 3.3.2 (artifacts/eda/)
- [5.2-8] Trên test RMSE tăng 7,284 → 10,911 triệu so với dev, trong khi tỷ lệ tin sai không quá 20 % gần như giữ nguyên (60,5 % và 60,3 %), nên sai số tăng ở số ít tin đoán lệch xa (Bảng 4.10) — nguồn: MC/metrics.json, MC/metrics_test.json
- [5.2-9] Lương phụ thuộc trường phụ: ngành giải thích 3,2 % biến thiên log-lương, kinh nghiệm 19,9 % (3.3.3); kinh nghiệm là một trong tám trường phụ — nguồn: mục 3.3.3 (artifacts/eda/)
- [5.2-10] Khi tin chỉ có tiêu đề, mô tả, yêu cầu, MAE dev tăng 3,480 → 5,046 triệu — nguồn: tasks/T30-mtl-rnn-h256.md
- [5.2-11] VietJobs-37K chỉ có ba cột này: MAE 5,994 triệu, R² trên log1p 0,093 (4.9); nhãn ngành của bộ này qua bảng quy đổi 60 → 16 nhóm chưa được duyệt — nguồn: MC/external_37k/
- [5.2-12] Chỉ học trên tin có công bố lương: trên tệp gốc (47.707 tin) 71,5 % tin công bố, từ 58,6 % đến 76,5 % theo ngành, ngành càng nhỏ càng ít công bố (3.3.4); kết quả chỉ nói về tin có công bố lương — nguồn: mục 3.3.4 (artifacts/eda/summary.json)
- [5.2-13] Hàm che lương còn sót số không đơn vị (8.000.000) và số viết tắt m/k (12m): 188 tin (0,62 %) vẫn thấy lương của mình (3.2.2) — nguồn: tasks/T33-lo-che-luong.md
- [5.2-14] Ảnh hưởng nhỏ: bỏ 25 tin như vậy khỏi dev, MAE 3,480 → 3,488 triệu (4.8.3) — nguồn: artifacts/eda/mask-leak-impact-dev.json
- [5.2-15] Tin gần trùng giữa các tập: làm sạch chỉ bỏ tin trùng khớp (3.2.1); 280 tin dev (11,6 %) và 710 tin test (11,7 %) gần trùng một tin train (Jaccard ≥ 0,9) — nguồn: tasks/T21-trung-gan-test-train.md
- [5.2-16] Trên 280 tin dev này macro-F1 chỉ 0,4747, so với 0,6551 trên phần còn lại (4.8.2) — nguồn: tasks/T21-trung-gan-test-train.md
> Gợi ý (tim-y): Mô hình chốt và các đầu RNN chỉ chạy một lần, nên độ dao động của chúng chưa đo được; chỉ đầu Dense có 5 lần chạy, độ lệch chuẩn macro-F1 0,0023–0,0068 (mục 4.8.1, 4.10) — nguồn: sal17 rows trong docs/04-results.md
> Gợi ý (tim-y): Đầu lương quá khớp: MAE train 1,051 triệu, dev 3,480 triệu (gấp 3,3 lần), R² log1p train 0,970 so với dev 0,667 (mục 4.8.1) — nguồn: MC/metrics_train.json
> Gợi ý (tim-y): Trần do nhãn không nhất quán trên train là macro-F1 0,8133; mô hình chốt trên train còn thiếu 0,1157 so với trần (mục 4.6, 4.8.1) — nguồn: artifacts/eda/t24-ceiling.json, MC/metrics_train.json

## 5.3. Hướng phát triển
> Hướng:
- [5.3-1] Mỗi hướng nhắm vào một hạn chế ở mục 5.2.
- [5.3-2] Xem lại nhóm nghề khác: gán tin về ngành gần nhất, hoặc tách khỏi bài toán phân loại.
- [5.3-3] Xem lại ranh giới giữa các ngành lớn gần nhau, bắt đầu từ năm cặp ở Bảng 4.13.
- [5.3-4] Kiểm tra nhãn lương ở hai đầu, sửa tin sai đơn vị trước khi huấn luyện, đo lại sai số trên tin lương cao.
- [5.3-5] Làm mô hình chịu được tin thiếu trường phụ (huấn luyện thêm trên bản chỉ giữ ba cột), duyệt bảng quy đổi 60 → 16 nhóm và chấm lại VietJobs-37K.
- [5.3-6] Mở rộng hàm che lương cho số không đơn vị và số viết tắt m/k.
- [5.3-7] Chia dữ liệu theo nhóm tin gần trùng thay vì chỉ theo tin trùng khớp.
> Gợi ý (tim-y): Chạy lại mô hình chốt và các đầu RNN nhiều lần để đo độ dao động, như đã làm với đầu Dense — nguồn: sal17 rows trong docs/04-results.md (RNN chỉ có một run mỗi cấu hình)
> Gợi ý (tim-y): Thêm điều chuẩn cho đầu lương để thu hẹp khoảng train–dev (1,051 → 3,480 triệu) — nguồn: MC/metrics_train.json
> Gợi ý (tim-y): Tinh chỉnh bộ mã hóa thay vì giữ đóng băng, nhắm vào phần độ lệch của bài toán ngành (thiếu 0,1157 so với trần ngay trên train) — nguồn: MC/metrics_train.json, artifacts/eda/t24-ceiling.json; bộ mã hóa đóng băng: src/vietjobs/dl/encode.py
