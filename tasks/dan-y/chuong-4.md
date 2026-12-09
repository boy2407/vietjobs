# Dàn ý Chương 4. CÀI ĐẶT THỬ NGHIỆM VÀ KẾT QUẢ

Nguồn: MỤC LỤC của Google Doc, revisionId AIABs5-66oc5vKO1rW8j_Dgts-NKANarFmITOVthcsL3e2HwSUs-w7YUlXBRqs-M626TcG9ZWopn0e94lcKwN0FKVwUYCGxiehZZ9BkfY58, đọc ngày 2026-12-09; ý tìm trong repo (chương chưa có chữ trên Doc). Bản gốc: chuong-4.goc.txt (chỉ có đề chương).

Cách sửa:
- Xóa một dòng ý để bỏ ý đó. Thêm một dòng "- " để thêm ý (không cần mã).
- Kéo dòng lên xuống để đổi thứ tự; kéo sang mục khác để chuyển mục.
- Sửa câu của một ý để đổi nội dung ý đó.
- Ghi dưới đề mục "> Hướng: ..." để đổi cách viết cả mục (gọn hơn, thêm ví dụ, đổi giọng...).
- Ghi dưới một ý "  > ..." để ghi chú riêng cho ý đó.
- Sửa dòng đề mục để đổi tên mục; thêm dòng "## ..." để thêm mục.

Quy ước trong file này: "mô hình chốt" là `dl-mtl-cafebert-rnn-sal17chunk-h256-s42`; "MC/" là `artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/`. Mọi số đo trên bộ dữ liệu đã làm sạch (dev 2.422 tin, test 6.056 tin).

> Hướng chung:
> Không bao giờ ghi lại (tác giả đã bỏ): cụm từ "hạt giống" và số hạt giống (42, 42–46).

## 4.1. Độ đo đánh giá
> Hướng:
- [4.1-1] Phân loại: độ đo chính là macro-F1; kèm macro-F1 bỏ lớp nhóm nghề khác và accuracy — nguồn: tasks/T29-nhap-4.1-do-do.md
- [4.1-2] Lương: độ đo chính là MAE (triệu đồng); kèm RMSE và R² trên log1p của lương — nguồn: tasks/T29-nhap-4.1-do-do.md
- [4.1-3] Mô hình Dense chạy 5 lần, báo trung bình ± độ lệch chuẩn — nguồn: tasks/T29-nhap-4.1-do-do.md
- [4.1-4] Chọn mô hình chỉ trên dev; chênh dưới 0,008 macro-F1 coi là hòa, khi hòa chọn mô hình đơn giản hơn — nguồn: docs/adr/0001-mo-hinh-chot.md
- [4.1-5] Test chấm một lần từ checkpoint đã lưu, không huấn luyện lại — nguồn: tasks/T28-cham-test-vast.md

## 4.2. Thiết lập tham số
> Hướng:
- [4.2-1] Bộ tham số chung: AdamW lr 3e-4, weight decay 0,01, dropout 0,3, batch 256, clip 1,0, tối đa 80 epoch, patience 12, trung bình bốn lớp ẩn cuối, chia đoạn, đọc chuỗi đã che lương — nguồn: MC/config.json, tasks/T23-train-lai.md
- [4.2-2] Hàm mất mát ngành: CE, trọng số lớp hiệu dụng β = 0,999, làm mịn nhãn 0,05 — nguồn: MC/config.json
- [4.2-3] Hàm mất mát lương: SmoothL1 β = 0,1, trọng số theo bảy khoảng lương 0/6/10/15/20/30/50/∞ triệu, trọng số 1,441 / 0,937 / 0,899 / 0,908 / 0,930 / 1,773 / 3,810 — nguồn: artifacts/eda/salary-bin-weights-train-v3.json
- [4.2-4] Độ dài tối đa: PhoBERT 256, CafeBERT / XLM-R / ViSoBERT 512, BamiBERT 1024 — nguồn: artifacts/eda/token_lengths-sal17-11c-5enc.json
### 4.2.1. Đầu Dense
> Hướng:
- [4.2.1-1] Một lớp ẩn 256 nút, chạy 5 lần, huấn luyện trên cpu — nguồn: artifacts/dl-cat-cafebert-dense-sal17chunk-s42/config.json
### 4.2.2. Đầu RNN
> Hướng:
- [4.2.2-1] BiGRU‖BiLSTM→CNN, SpatialDropout 0,2 — nguồn: artifacts/dl-cat-cafebert-rnn-sal17chunk-s42/config.json
- [4.2.2-2] RNN đơn nhiệm và đa nhiệm h100: 100 nút ẩn, 50 kênh tích chập; mô hình chốt: 256 nút ẩn, 64 kênh — nguồn: các config.json tương ứng, MC/config.json
### 4.2.3. Mô hình đa nhiệm
> Hướng:
- [4.2.3-1] Thân dùng chung, hệ số α = 5 cho phần mất mát lương — nguồn: MC/config.json
- [4.2.3-2] Mỗi đầu giữ checkpoint riêng: đầu ngành epoch 19 theo macro-F1, đầu lương epoch 78 theo MAE, chạy đủ 80 epoch — nguồn: MC/metrics.json

## 4.3. Môi trường thực nghiệm
> Hướng:
- [4.3-1] Mô hình chốt huấn luyện trên GPU RTX 5080 16 GB, RAM 61 GB; Python 3.12, torch 2.14.1; 12.715,6 giây (khoảng 3 giờ 32 phút) — nguồn: MC/metrics.json (env), vast/dot-30-t28-cham-test.md
- [4.3-2] Các mô hình RNN dùng để so sánh cũng huấn luyện trên GPU, mỗi mô hình chạy một lần (không ghi tên GPU) — nguồn: env.json của từng lần chạy
- [4.3-3] Đầu Dense chạy trên máy có GPU RTX 5060: mã hóa văn bản trên GPU, huấn luyện đầu Dense trên CPU của máy đó, 6–22 giây mỗi lần — nguồn: tasks/T23-train-lai.md
- [4.3-4] Trước khi chấm test, mọi lần chạy được chấm lại trên dev và khớp metrics.json trong 1e-3 — nguồn: tasks/T28-cham-test-vast.md

## 4.4. Giai đoạn 1: đầu Dense trên năm bộ mã hóa
> Hướng:
- [4.4-1] Mọi số ở mục này là dev, trung bình ± độ lệch chuẩn trên 5 lần chạy — nguồn: docs/06-baseline-dl.md §5.10
### 4.4.1. Phân loại ngành nghề
> Hướng:
- [4.4.1-1] [Bảng] macro-F1 khi cắt bỏ: PhoBERT 0,6182 ± 0,0067; CafeBERT 0,6231 ± 0,0047; XLM-R 0,6159 ± 0,0038; ViSoBERT 0,5795 ± 0,0064; BamiBERT 0,6149 ± 0,0033 — nguồn: artifacts/dl-cat-*-dense-sal17-s4{2..6}/metrics.json
- [4.4.1-2] CafeBERT cao nhất; macro-F1 bỏ lớp nhóm nghề khác 0,6581 ± 0,0025 — nguồn: như trên
### 4.4.2. Ước lượng lương
> Hướng:
- [4.4.2-1] [Bảng] MAE khi cắt bỏ: PhoBERT 4,146; CafeBERT 4,122; XLM-R 4,138; ViSoBERT 4,529; BamiBERT 4,159 — nguồn: artifacts/dl-sal-*-dense-sal17-s4{2..6}/metrics.json
- [4.4.2-2] ViSoBERT kém rõ ở cả hai bài toán — nguồn: như trên
### 4.4.3. Đa nhiệm Dense
> Hướng:
- [4.4.3-1] [Bảng] macro-F1 / MAE: PhoBERT 0,6116 / 4,115; CafeBERT 0,6248 / 4,092; XLM-R 0,6092 / 4,158; ViSoBERT 0,5818 / 4,531; BamiBERT 0,6066 / 4,171 — nguồn: artifacts/dl-mtl-*-dense-sal17-s4{2..6}/metrics.json
### 4.4.4. Cắt bỏ và cắt đoạn
> Hướng:
- [4.4.4-1] Cắt bỏ làm PhoBERT mất 21,4 % token, các bộ 512 token mất khoảng 5 %, BamiBERT 0,10 % — nguồn: artifacts/eda/token_lengths-sal17-11c-5enc.json
- [4.4.4-2] Cắt đoạn, phân loại: CafeBERT 0,6296 ± 0,0023 (+0,0064, cả 5 lần chạy đều tăng); PhoBERT 0,6203; XLM-R 0,6171; ViSoBERT 0,5807; BamiBERT 0,6144 — nguồn: artifacts/dl-cat-*-dense-sal17chunk-s4{2..6}/metrics.json
- [4.4.4-3] Cắt đoạn, lương: PhoBERT 4,087 (−0,059, cả 5 lần chạy); CafeBERT 4,103 — nguồn: artifacts/dl-sal-*-dense-sal17chunk-s4{2..6}/metrics.json
- [4.4.4-4] Cắt đoạn, đa nhiệm: macro-F1 CafeBERT 0,6258; MAE PhoBERT 4,053, CafeBERT 4,063 — nguồn: artifacts/dl-mtl-*-dense-sal17chunk-s4{2..6}/metrics.json
- [4.4.4-5] Với 799 tin dev ngắn, PhoBERT cho vectơ giống hệt giữa hai cách, nên cắt đoạn không làm hỏng tin ngắn — nguồn: logs/t23-chunk-gate.txt
- [4.4.4-6] Từ đây cắt đoạn là cấu hình chính — nguồn: tasks/T23-train-lai.md (2026-11-25)

## 4.5. Giai đoạn 2: đầu RNN và đa nhiệm RNN
> Hướng:
- [4.5-1] Mọi số ở mục này là dev, mỗi cấu hình chạy một lần, cắt đoạn — nguồn: docs/04-results.md (các dòng *-rnn-sal17chunk-s42)
### 4.5.1. RNN đơn nhiệm
> Hướng:
- [4.5.1-1] [Bảng] macro-F1: PhoBERT 0,6330; CafeBERT 0,6406; XLM-R 0,6290; ViSoBERT 0,6210; BamiBERT 0,6402; cao hơn Dense cắt đoạn 0,011–0,040 — nguồn: docs/04-results.md
- [4.5.1-2] [Bảng] MAE: PhoBERT 3,540; CafeBERT 3,610; XLM-R 3,556; ViSoBERT 3,715; BamiBERT 3,553; thấp hơn Dense cắt đoạn 0,49–0,81 — nguồn: docs/04-results.md
- [4.5.1-3] Đầu lương của PhoBERT, XLM-R, ViSoBERT đạt tốt nhất ở epoch 75–79/80, tức vẫn còn đang giảm — nguồn: các metrics.json tương ứng
- [4.5.1-4] Lần chạy lương CafeBERT đầu tiên dừng ở epoch 53 và được chạy lại — nguồn: logs/desktop/ (tệp "-chet-0445")
### 4.5.2. Đa nhiệm RNN
> Hướng:
- [4.5.2-1] [Bảng] h100, macro-F1 / MAE: PhoBERT 0,6399 / 3,716; CafeBERT 0,6320 / 3,508; XLM-R 0,6284 / 3,683; ViSoBERT 0,6167 / 3,737; BamiBERT 0,6298 / 3,700 — nguồn: docs/04-results.md
- [4.5.2-2] [Bảng] h256, macro-F1 / MAE: CafeBERT 0,6425 / 3,480; BamiBERT 0,6420 / 3,51; XLM-R 0,6381 / 3,60; PhoBERT 0,6380 / 3,51; ViSoBERT 0,6117 / 3,67 — nguồn: docs/04-results.md (*-h256-s42)
- [4.5.2-3] Chọn CafeBERT h256: cao nhất dev ở cả hai bài toán; RNN đơn nhiệm hòa (0,6406; 3,540) nên một mô hình đa nhiệm được chọn vì đơn giản hơn; BamiBERT h256 là phương án tương đương — nguồn: docs/adr/0001-mo-hinh-chot.md

## 4.6. Thử nghiệm xử lý nhãn nhiễu
> Hướng:
- [4.6-1] Thiết lập: CafeBERT, đầu Dense cắt đoạn, chạy 5 lần, trên cpu — nguồn: tasks/T24-tran-nhan-11c.md
- [4.6-2] Ngưỡng đặt trước khi chạy: phải tăng ít nhất 0,01 macro-F1 trung bình 5 lần chạy — nguồn: tasks/T24-tran-nhan-11c.md
- [4.6-3] [Bảng] macro-F1: gốc 0,6296 ± 0,0023; nhãn mềm 0,6300 ± 0,0029; SCE 0,6233 ± 0,0044; GCE 0,6226 ± 0,0059; điều chỉnh logit τ = 1 0,4532 ± 0,0015 — nguồn: artifacts/dl-cat-cafebert-dense-sal17chunk-t24*-s4{2..6}/metrics.json
- [4.6-4] SCE và GCE tăng accuracy (0,6703; 0,6709 so với 0,6634) nhưng giảm macro-F1 — nguồn: như trên
- [4.6-5] Không cách nào qua ngưỡng; không chạy lại trên mô hình chốt — nguồn: tasks/T24-tran-nhan-11c.md (tác giả chốt 2026-12-03)
- [4.6-6] Trần do nhãn: đoán nhãn đa số theo nội dung ba cột trong train cho macro-F1 0,8133 — nguồn: artifacts/eda/t24-ceiling.json

## 4.7. Kết quả end to end của mô hình chốt
> Hướng:
### 4.7.1. Kết quả trên dev
> Hướng:
- [4.7.1-1] Phân loại: macro-F1 0,6425; bỏ lớp nhóm nghề khác 0,6764; accuracy 0,6775 — nguồn: MC/metrics.json
- [4.7.1-2] Lương: MAE 3,480; RMSE 7,284; R² log 0,667; 60,5 % tin sai không quá 20 %; 65,3 % tin sai không quá 3 triệu — nguồn: MC/metrics.json
### 4.7.2. Kết quả trên test
> Hướng:
- [4.7.2-1] Phân loại: macro-F1 0,6262; bỏ lớp nhóm nghề khác 0,6653; accuracy 0,6684 — nguồn: MC/metrics_test.json
- [4.7.2-2] Lương: MAE 3,847; RMSE 10,911; R² log 0,642; 60,3 % tin sai không quá 20 %; 63,7 % tin sai không quá 3 triệu — nguồn: MC/metrics_test.json
- [4.7.2-3] So với dev: macro-F1 giảm 0,016, MAE tăng 0,37 — nguồn: MC/metrics.json, MC/metrics_test.json
- [4.7.2-4] Điểm test này được mở sau khi đã xem test của bản h100 và kết quả VietJobs-37K, nên không phải kết quả giữ kín hoàn toàn — nguồn: docs/adr/0001-mo-hinh-chot.md
### 4.7.3. Đối chiếu với các mốc cơ sở
> Hướng:
- [4.7.3-1] Mốc không mô hình: luôn đoán lớp lớn nhất cho macro-F1 0,0203 (accuracy 0,1941); đoán trung vị 13,5 triệu cho MAE 5,586 — nguồn: artifacts/eda/floors-sal17-11c.json
- [4.7.3-2] Dò tuyến tính trên cùng vectơ CafeBERT: macro-F1 0,5943; MAE 4,20 — nguồn: docs/04-results.md (probe-cafebert-*-sal17chunk)
- [4.7.3-3] Mô hình chốt hơn dò tuyến tính 0,0482 macro-F1 và giảm 0,72 MAE — nguồn: tính từ hai nguồn trên
### 4.7.4. Ba tin minh họa
> Hướng:
- [4.7.4-1] Ba tin lấy từ dev, mỗi tin cho một tình huống: đoán đúng cả hai, sai ngành ở cặp hay nhầm nhất, sai lương lớn. Với mỗi tin nêu tiêu đề, vài ý của mô tả, nhãn thật, nhãn đoán kèm xác suất, lương thật và lương đoán.
- [4.7.4-2] Tin 1, "Nhân Viên Điều Hành Tour" (Hà Nội, 1 năm kinh nghiệm): mô tả là đặt vé máy bay, khách sạn, xe cho tour. Mô hình đoán đúng du lịch – nhà hàng với xác suất 0,82 (kinh doanh – bán hàng 0,12). Lương thật 11,0 triệu, đoán 11,1 triệu — nguồn: MC/predictions_dev.parquet và data/processed/splits-sal17-11c/dev.csv, dòng 42
- [4.7.4-3] Tin 2, "Nhân Viên Tư Vấn Du Lịch" (Hồ Chí Minh): mô tả là tư vấn, chốt đơn hàng tại sự kiện du lịch, chăm sóc khách hàng. Nhãn thật du lịch – nhà hàng, mô hình đoán kinh doanh – bán hàng với xác suất 0,41 (du lịch 0,28). Lương đoán vẫn đúng: thật 17,0, đoán 17,1 triệu. Tin thuộc cặp ngành bị nhầm nhiều nhất ở Bảng 4.12 — nguồn: MC/predictions_dev.parquet và data/processed/splits-sal17-11c/dev.csv, dòng 114
- [4.7.4-4] Tin 3, "Lập Trình Viên Từ N3 (Visa Nhanh)": yêu cầu tiếng Nhật N3; phúc lợi tính bằng yên và theo ngày lễ của Nhật. Ngành đoán đúng công nghệ thông tin (0,87), nhưng lương thật 80,0 triệu, đoán 23,5 triệu. Trường quốc gia của tin ghi Việt Nam, nên dấu hiệu làm việc ở Nhật chỉ nằm trong văn bản — nguồn: MC/predictions_dev.parquet và data/processed/splits-sal17-11c/dev.csv, dòng 990
  > Chọn tin: tin 1 và tin 3 trong số tin đoán đúng ngành; tin 2 trong số tin du lịch bị đoán là kinh doanh. Nếu muốn đổi tin khác, ghi chú ở đây.

## 4.8. Phân tích lỗi
> Hướng:
### 4.8.1. Lỗi phân loại
> Hướng:
- [4.8.1-1] Mô hình chốt đoán sai 781 trên 2.422 tin dev — nguồn: artifacts/eda/loi-xung-dot-dev.json
- [4.8.1-2] [Bảng] Năm cặp ngành nhầm nhiều nhất (hai chiều): du lịch↔kinh doanh 52 + 53; du lịch↔sản xuất 29 + 9; marketing↔thiết kế 29 + 14; kinh doanh↔marketing 19 + 7; kinh doanh↔sản xuất 21 + 23 — nguồn: artifacts/eda/loi-xung-dot-dev.json
- [4.8.1-3] 256 lỗi (32,8 %) nằm ở năm cặp này; 733 lỗi (93,9 %) nằm ở 62 trên 120 cặp có ít nhất một nhóm tin xung đột nhãn trong train — nguồn: artifacts/eda/loi-xung-dot-dev.json
- [4.8.1-4] Trong train, trên chuỗi 11 cột mô hình đọc, còn 507 nhóm tin giống hệt nhưng khác nhãn (1.034 tin, 4,7 %); năm cặp trên có 60 / 47 / 32 / 31 / 26 nhóm — nguồn: artifacts/eda/xung-dot-11c.json
  > Ý này bạn đã bỏ ở Chương 3 và nói để phần phân tích lỗi ở chương sau, nên tôi đưa vào đây.
- [4.8.1-5] 280 tin dev gần trùng tin train (Jaccard ≥ 0,9): trên 2.142 tin còn lại macro-F1 0,6551, trên 280 tin này 0,4747 — nguồn: artifacts/eda/near_dup_dev_score-splits-sal17-11c.json
### 4.8.2. Lỗi ước lượng lương theo khoảng lương
> Hướng:
- (chưa tìm thấy ý trong repo) — bảng sai số theo khoảng lương chỉ có cho bản h100 (docs/figures/t26/summary.json), chưa đo cho mô hình chốt
- [4.8.2-1] 25 tin dev còn lộ mức lương sau khi che: MAE toàn dev 3,4804, bỏ 25 tin này 3,4878 — lỗ che không làm điểm đẹp lên — nguồn: artifacts/eda/mask-leak-impact-dev.json

## 4.9. Đánh giá trên tập dữ liệu ngoài (VietJobs-37K)
> Hướng:
- [4.9-1] 6.114 tin sau xóa trùng; nhãn ngành chấm trên 2.814 tin một nhãn qua bảng quy đổi 60 → 16 ngành (bản nháp, chưa duyệt); nhãn lương là nhãn bạc, độ chính xác 97,0 % — nguồn: docs/10-danh-gia-ngoai.md §4.1
- [4.9-2] Mô hình chốt: macro-F1 0,6291; MAE 5,994; R² log 0,093 — nguồn: MC/external_37k/metrics.json
- [4.9-3] Nguyên nhân đo được: VietJobs-37K chỉ có ba cột văn bản; trên dev bỏ tám trường phụ thì MAE 3,480 → 5,046, macro-F1 0,6425 → 0,6234 — nguồn: logs/t30-dev3cot-h256.txt, tasks/T30
- [4.9-4] Bộ dữ liệu này chỉ dùng để nêu giới hạn, không dùng để chọn mô hình — nguồn: docs/bao-cao/quy-uoc-viet.md

## 4.10. Thảo luận
> Hướng:
- [4.10-1] Đầu RNN hơn Dense ở cả năm bộ mã hóa, phần tăng ở lương lớn hơn ở ngành — nguồn: docs/04-results.md
- [4.10-2] Mô hình chốt còn cách trần do nhãn 0,17 macro-F1 (0,6425 so với 0,8133) — nguồn: MC/metrics.json, artifacts/eda/t24-ceiling.json
- [4.10-3] Đầu ngành đạt đỉnh sớm (epoch 19) rồi giảm còn 0,6161 ở epoch 80; đầu lương đến epoch 78 vẫn còn cải thiện — nguồn: logs/dl-mtl-cafebert-rnn-sal17chunk-h256-s42.txt
- [4.10-4] Dense chạy 5 lần có độ lệch chuẩn 0,002–0,007; RNN và mô hình chốt chỉ chạy một lần nên chưa đo được độ dao động này — nguồn: docs/06-baseline-dl.md §5.10, docs/adr/0001-mo-hinh-chot.md
- [4.10-5] Trên test, 710 tin (11,7 %) gần trùng tin train (Jaccard ≥ 0,9) — nguồn: artifacts/eda/near_dup_test-splits-sal17-11c.json
