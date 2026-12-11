# T29 — hệ thống biểu đồ cho mục 4.8.3 (độ lệch, phương sai, lỗi)

Script: `scripts/t29_figs_483.py` (`.venv`). Hình: `docs/figures/bv/bv-11a` … `bv-16b`, mỗi hình một PNG 300 dpi
và một PDF. Mọi số đọc từ `artifacts/` và `docs/04-results.md`; script có cổng kiểm: độ lệch chuẩn khớp
`variance-v3.json`, số lỗi (781) và số lỗi ở cặp xung đột (733) khớp `loi-xung-dot-dev.json`, macro-F1 dev ở epoch tốt
nhất khớp `metrics.json`. Hình cũ `bv-01…bv-04` (script `t29_variance_figs.py`, `t29_bias_variance_figs.py`) bị bộ
này thay thế.

## Bước 1–3. Dữ liệu có sẵn, còn thiếu, cách lấy

| # | Biểu đồ | Câu hỏi | Dữ liệu dùng | Loại | Làm được? |
|---|---|---|---|---|---|
| 1 | Đường học (11a, 11b, 11c) | Quá khớp xuất hiện khi nào; checkpoint nào tốt nhất | `history.jsonl` (80 epoch: mất mát train, macro-F1 và MAE dev), `metrics_train.json` | Đường | Có, thiếu mất mát dev và macro-F1 train theo epoch |
| 2 | Train–dev–test (12a, 12b) | Có học được không; độ lệch; phương sai; tổng quát hóa | `metrics_train/metrics/metrics_test.json`, `t24-ceiling.json`, `floors-sal17-11c.json`, dòng dò tuyến tính trong `04-results.md` | Cột nhóm | Có; mốc cơ sở chỉ có trên dev |
| 3 | Độ ổn định (13a, 13b) | Chạy lại có cho kết quả gần nhau không | `metrics.json` của 65 + 25 lần chạy thân Dense | Điểm + thanh sai số | Có cho thân Dense; thân RNN mỗi cấu hình chạy 1 lần |
| 4 | Ma trận nhầm lẫn (14) | Ngành nào bị nhầm với ngành nào | `predictions_dev.parquet`, `train.csv` (cặp xung đột) | Bản đồ nhiệt | Có |
| 5 | Mức giảm sau epoch tốt nhất (15) | Thân nào quá khớp theo epoch rõ hơn | `variance-v3.json` (80 lần chạy) | Hộp + điểm | Có |
| 6 | Lỗi theo cặp xung đột (16a, 16b) | Lỗi có tập trung ở cặp ngành xung đột nhãn không | như biểu đồ 4 | Cột ngang, cột chồng | Có |

Dữ liệu còn thiếu và có lấy được không:

- **Mất mát trên dev theo epoch**: không ghi trong `history.jsonl`. Không lấy lại được, vì chỉ lưu checkpoint tốt
  nhất (`best.pt`, `best_sal.pt`), không lưu checkpoint từng epoch. Muốn có phải huấn luyện lại và ghi thêm cột.
- **Macro-F1 và MAE trên train theo epoch**: cùng lý do. Hiện chỉ có một điểm train tại checkpoint chọn (Đợt 33);
  hình 11b, 11c vẽ đúng một điểm đó, không nối thành đường.
- **Mốc cơ sở trên train và test**: dò tuyến tính và mốc không mô hình chỉ chấm trên dev; hình để trống, không suy ra.
- **Độ ổn định của thân RNN và của mô hình chốt**: mỗi cấu hình RNN chạy một lần. Muốn có cần chạy thêm 4 lần
  cấu hình chốt (cần GPU).
- **Phương sai do đổi tập train** (ví dụ chia lại hoặc bootstrap): chưa có thí nghiệm nào.

## Bước 6. Phân tích và chú thích từng hình

### Hình 12a, 12b — train, dev, test và các mốc so sánh

Chú thích đề xuất:
- *Hình 4.a: Macro-F1 của mô hình chốt trên train, dev, test so với mốc tham chiếu (train) và hai mốc cơ sở (dev).*
- *Hình 4.b: MAE của mô hình chốt trên train, dev, test so với hai mốc cơ sở (dev).*

1. **Quan sát.** Ở bài toán ngành, khoảng lớn nhất nằm giữa mốc tham chiếu và train. Ở bài toán lương, khoảng lớn
   nhất nằm giữa train và dev.
2. **Bằng chứng.** Ngành: mốc 0,8133, train 0,6976, dev 0,6425, test 0,6262; dò tuyến tính 0,5943, đoán lớp đông nhất
   0,0203. Lương: train 1,051, dev 3,480, test 3,847 triệu; dò tuyến tính 4,20, đoán trung vị 5,586.
3. **Diễn giải.** Mô hình học được: hơn dò tuyến tính 0,0482 macro-F1 và 0,72 triệu MAE trên dev. Ngành có độ lệch
   0,1157 (mốc trừ train), gấp đôi phương sai 0,0550 (train trừ dev). Lương có MAE dev gấp 3,3 lần train.
4. **Hệ quả.** Ngành cần mô hình khớp train tốt hơn hoặc nhãn sạch hơn; lương cần giảm khoảng train–dev.
5. **Giới hạn.** Mốc 0,8133 tính trên ba cột chính, mô hình đọc 11 cột, nên chỉ là mốc gần đúng. Lương không có mốc
   tham chiếu, nên không tính được độ lệch. Khoảng dev–test nhỏ không chứng minh phương sai thấp.

### Hình 11b, 11c (và 11a) — đường học

Chú thích đề xuất:
- *Hình 4.c: Macro-F1 trên dev của mô hình chốt theo epoch; điểm train chấm tại checkpoint chọn.*
- *Hình 4.d: MAE trên dev của mô hình chốt theo epoch; điểm train chấm tại checkpoint chọn.*
- (tùy chọn) *Hình: Mất mát phân loại trên train theo epoch.*

1. **Quan sát.** Macro-F1 dev tăng nhanh tới khoảng epoch 10, đạt đỉnh ở epoch 19, rồi đi ngang hơi giảm. MAE dev
   giảm chậm tới epoch 78.
2. **Bằng chứng.** Macro-F1 dev 0,2147 (epoch 1) → 0,6425 (epoch 19) → 0,6161 (epoch 80). Mất mát phân loại trên train
   vẫn giảm: 1,277 (epoch 19) → 0,891 (epoch 80). MAE dev 4,302 (epoch 1) → 3,480 (epoch 78) → 3,509 (epoch 80).
3. **Diễn giải.** Đầu ngành quá khớp sau epoch 19: mô hình tiếp tục khớp train nhưng dev không lên. Đầu lương chưa
   có dấu hiệu quá khớp theo epoch trong 80 epoch.
4. **Hệ quả.** Lưu checkpoint riêng cho từng đầu giữ được 0,6425 thay vì 0,6161. Khoảng train–dev lớn của lương
   không do học quá lâu.
5. **Giới hạn.** Không có mất mát dev và macro-F1 train theo epoch, nên không vẽ được hai đường train và dev song
   song; khoảng train–dev chỉ biết tại checkpoint chọn.

### Hình 15 — mức giảm sau epoch tốt nhất, thân Dense và thân RNN

Chú thích đề xuất: *Hình 4.e: Mức giảm macro-F1 dev từ epoch tốt nhất tới epoch cuối, 65 lần chạy thân Dense và
15 lần chạy thân RNN (mọi bộ mã hóa).*

1. **Quan sát.** Thân RNN giảm nhiều hơn thân Dense sau epoch tốt nhất.
2. **Bằng chứng.** Trung vị 0,0157 (RNN) so với 0,0093 (Dense); khoảng tứ phân vị 0,0134–0,0228 so với 0,0059–0,0149.
3. **Diễn giải.** Thân RNN quá khớp theo epoch rõ hơn.
4. **Hệ quả.** Chọn checkpoint theo dev quan trọng hơn với thân RNN.
5. **Giới hạn.** Hai nhóm khác nhau về số lần chạy và về cấu hình; không có thí nghiệm giữ nguyên mọi thứ chỉ đổi số
   tham số, nên không kết luận số tham số là nguyên nhân duy nhất.

### Hình 13a (và 13b) — độ ổn định qua 5 lần chạy

Chú thích đề xuất: *Hình 4.f: Macro-F1 trên dev của 13 cấu hình thân Dense, mỗi cấu hình 5 lần chạy; vạch là trung
bình ± độ lệch chuẩn.* (13b tương tự cho MAE của 5 cấu hình lương.)

1. **Quan sát.** Các lần chạy của cùng cấu hình nằm sát nhau; khoảng cách giữa các bộ mã hóa lớn hơn nhiều.
2. **Bằng chứng.** Độ lệch chuẩn macro-F1 từ 0,0023 đến 0,0068, đều dưới ngưỡng hòa 0,008; MAE từ 0,024 đến 0,035
   triệu.
3. **Diễn giải.** Kết quả lặp lại được khi chạy lại trên cùng tập train.
4. **Hệ quả.** Chênh lệch dưới 0,008 giữa hai cấu hình được coi là hòa (mục 4.1).
5. **Giới hạn.** Đây là độ ổn định khi khởi tạo ngẫu nhiên khác nhau, không phải phương sai khi đổi tập train. Mô
   hình chốt và các cấu hình RNN chỉ chạy một lần.

### Hình 16b, 16a — lỗi và xung đột nhãn

Chú thích đề xuất:
- *Hình 4.g: Tỷ lệ lỗi phân loại trên dev thuộc các cặp ngành có tin xung đột nhãn trong train.*
- *Hình 4.h: Mười cặp ngành có nhiều tin dev bị đoán sai nhất (cộng hai chiều).*

1. **Quan sát.** Gần như mọi lỗi rơi vào cặp ngành mà chính train có tin trùng nội dung mang hai nhãn. Cả mười cặp
   nhiều lỗi nhất đều là cặp như vậy.
2. **Bằng chứng.** 733 trên 781 lỗi (93,9 %). Cặp du lịch ↔ kinh doanh chiếm 105 lỗi (13,4 %); bốn cặp kế tiếp 38–45
   lỗi mỗi cặp.
3. **Diễn giải.** Lỗi tập trung ở ranh giới mà nhãn train không nhất quán, không phân bố đều.
4. **Hệ quả.** Một phần lỗi không do mô hình mà do nhãn; khoảng tới mốc tham chiếu đã tính phần này.
5. **Giới hạn.** 62 trên 120 cặp ngành có xung đột, nên phép đếm này rộng. Đây là liên hệ, chưa phải nhân quả.

### Hình 14 — ma trận nhầm lẫn

Chú thích đề xuất: *Hình 4.i: Ma trận nhầm lẫn của mô hình chốt trên dev, chuẩn hóa theo ngành thật (%); viền nâu
đánh dấu cặp ngành có tin xung đột nhãn trong train.*

1. **Quan sát.** Lớp kinh doanh, bán hàng hút lỗi từ nhiều lớp; một số lớp nhỏ vẫn đoán tốt.
2. **Bằng chứng.** Đúng cao nhất: tài chính 91 %, logistics 87 %. Thấp nhất: nhóm nghề khác 21 %, thiết kế 48 % (27 %
   bị đoán thành xây dựng), kinh doanh 51 %, du lịch 58 % (17 % thành kinh doanh). Ngôn ngữ (19 tin) đạt 79 %.
3. **Diễn giải.** Lỗi đi theo mức chồng lấn nội dung giữa ngành hơn là theo cỡ lớp.
4. **Hệ quả.** Cải thiện cần nhắm vào vài ranh giới cụ thể.
5. **Giới hạn.** Dev nhỏ: lớp nhỏ nhất 14 tin, một tin đổi 7 điểm phần trăm.

## Bước 7. Thứ tự đặt hình trong 4.8.3

1. Hình 12a, 12b — khả năng học, độ lệch, phương sai, tổng quát hóa trong một cái nhìn.
2. Hình 11b, 11c — quá khớp theo epoch và lý do chọn checkpoint.
3. Hình 15 — so thân Dense và RNN.
4. Hình 13a — độ ổn định (13b đưa vào nếu cần nói về lương).
5. Hình 16b, 16a — vì sao còn sai.

Hình 11a và 13b là tùy chọn. Hình 14 trùng mục đích với Bảng 4.12, 4.13 ở mục 4.8.1: nếu dùng, nên đặt ở 4.8.1
thay vì 4.8.3.
