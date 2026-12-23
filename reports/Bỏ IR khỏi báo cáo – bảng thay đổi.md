# Bỏ hướng IR và trần accuracy khỏi báo cáo – bảng thay đổi (2026-12-21)

## 1. Bản sao đã chỉnh sửa

- Bản sao: [Báo Cáo Khoá Luận Tốt Nghiệp – bản sửa bỏ IR (2026-12-21)](https://docs.google.com/document/d/1zS4u85OlAnNJp6h6Ie5XgzqjnmLCt1dorU7pkjgztM0/edit), — đã chuyển vào thùng rác Drive ngày 2026-12-23; mọi thay đổi đã nằm trong Doc gốc.
  cùng thư mục Drive với Doc gốc.
- Doc gốc `18Dee72OQjqRkTHYu-vMBZmSZ1FKdpAOzrM3lQlo3pTw` **không bị sửa**. Bản sao được tạo từ bản gốc
  sửa lần cuối lúc 2026-12-21 10:08 (giờ VN).
- `docs/bao-cao/*.md` **không đổi** (vẫn là bản phản chiếu của Doc gốc). Khi tác giả chọn bản sao làm bản
  chính, cần đồng bộ lại repo theo Rule 15.
- Không đổi mã huấn luyện, dữ liệu hay số liệu thực nghiệm. Chỉ một script vẽ hình được sửa (mục 3).

## 2. Bảng tổng hợp thay đổi

| Chương | Mục | Nội dung cũ | Nội dung mới | Lý do |
|---|---|---|---|---|
| 1 | 1.2 | Ví dụ “kinh doanh bất động sản”, “quản trị website” | Giữ nguyên | Bằng chứng độc lập từ dữ liệu, không suy từ IR, không nêu tỷ lệ nhãn sai |
| 1 | 1.5 | Ý 2: mô hình chốt nhầm du lịch ↔ kinh doanh 105 lần, cặp có nhiều nhóm tin xung đột nhất; ý 3 gộp lương lệch và tin dài | Năm thách thức: lệch lớp (giữ); nội dung các ngành chồng lấn (từ “nhân viên” ở bốn ngành lớn, mục 3.3.6); tin dài hơn giới hạn bộ mã hóa (67,4 %, 21,6 %, 18,7 %); lương lệch phải (12,15; 50 / 500 triệu); đầu vào khác nhau giữa VietJobs (11 cột) và VietJobs-37K (3 cột) | Bỏ kết quả chi tiết của mô hình chốt khỏi phần đặt vấn đề; tách theo đúng năm thách thức được yêu cầu |
| 1 | 1.6 | Năm mục tiêu, (3) gộp Dense, RNN, đa nhiệm | Sáu mục tiêu: biểu diễn; so năm bộ mã hóa; Dense và RNN; đơn nhiệm và đa nhiệm; mốc cơ sở; test và VietJobs-37K | Theo danh sách mục tiêu yêu cầu; không thêm mục tiêu IR |
| 1 | 1.9 | Bốn đóng góp, trong đó “Hai phép đo giới hạn của dữ liệu: … 3,2 % … trần accuracy 0,8079” | Năm đóng góp: mô hình đa nhiệm (dev, test); so sánh năm bộ mã hóa và hai đầu mạng; đánh giá cắt bỏ / cắt đoạn; tổng quát hóa trên VietJobs-37K; giao thức chống rò rỉ (giữ) | Bỏ đóng góp dựa trên IR. Con số 3,2 % vẫn nằm ở mục 3.3.3 (eta² trên 30.279 tin) nên không cần chuyển |
| 2 | 2.4.2 | “Độ lệch và phương sai”: định nghĩa bias/variance, đo độ lệch từ mốc tham chiếu (mục 4.6) | “Sai số huấn luyện và khả năng tổng quát hóa”: sai số huấn luyện, sai số kiểm định, khoảng cách tổng quát hóa, công thức (2.7)–(2.9), thiếu khớp, quá khớp, đường học, độ dao động giữa các hạt giống | Bỏ cách ước lượng độ lệch bằng trần; giữ phần lý thuyết dùng ở 4.8.1 |
| 2 | 2.4.3 | “… và trần do nhãn được đo ở mục 4.6.” | Thêm: F1 từng ngành đặt cạnh số tin để xem lệch lớp; lỗi rơi vào cặp có nhãn nhiễu không chứng minh lỗi do nhãn sai | Bỏ tham chiếu tới trần; giữ Error Analysis, Confusion Matrix, Label Noise, Class Imbalance, Distribution Shift |
| 2 | 2.4.4 | “một phần lỗi đã chẩn đoán ở mục 2.4.2” | “một vấn đề đã chẩn đoán, như thiếu khớp hay quá khớp ở mục 2.4.2” | Khớp với 2.4.2 mới |
| 3 | toàn chương | — | Không đổi | Không có nội dung IR. Bước bỏ 5.220 tin trùng 17 cột khác nhãn (3.2.1) là làm sạch / chống rò rỉ, được giữ |
| 4 | 4.6 | Đoạn thiết lập + Bảng 4.9 + nhận xét + đoạn đo trần theo Liu và Setiono (gom ba trường, nhãn đa số, quy tắc hòa, 0,8079; 0,8133; 0,7879) | Năm bước: mục đích; phương pháp nhãn mềm; thiết lập (CafeBERT, Dense, cắt đoạn, 5 lần, ngưỡng 0,01); Bảng 4.9 (giữ); nhận xét (+0,0004 macro-F1, +0,0029 accuracy, 4/5 lần tăng) | Thử nghiệm nhãn mềm là thực nghiệm thật, độc lập với phép tính IR nên giữ mục 4.6; bỏ toàn bộ đoạn trần |
| 4 | 4.8 | “phần sai còn lại thuộc độ lệch hay phương sai” | “khớp tập huấn luyện và tổng quát hóa sang tin chưa thấy đến đâu” | Theo tên mới của 4.8.1 |
| 4 | 4.8.1 | “Độ lệch và phương sai”: độ lệch = mốc tham chiếu − train; ngành “bị giới hạn bởi độ lệch” (cách trần 0,1275; cách 0,8133 là 0,1157); lương “bị giới hạn bởi phương sai”; tóm tắt bias / variance | “Phân tích quá trình huấn luyện và khả năng tổng quát hóa”: accuracy, macro-F1, MAE trên train / dev / test; Gap_Acc 0,0029, Gap_F1 0,0550, Gap_MAE 2,429; vì sao hai khoảng cách ngành khác nhau; accuracy train chỉ 0,6805; R² log 0,970 / 0,667; epoch 19 và 78; RNN quá khớp theo epoch hơn Dense; Dense đa nhiệm 5 lần: khoảng cách 0,0321 ± 0,0120 và 1,386 ± 0,517; dev → test | Bỏ mọi lập luận dựa trên trần; không gọi khoảng cách là bias / variance; chỉ dùng số đã đo |
| 4 | 4.8.2 | Bảng 4.13, Hình 4.8, Hình 4.9, đoạn 93,9 % (đã ghi “chưa chứng minh nhãn là nguyên nhân”) | Giữ nguyên | Không dựa trên IR hay trần; là phân tích lỗi theo cặp ngành (xem mục 6) |
| 4 | 4.8.3 | — | Không đổi | Độc lập với IR |
| 4 | 4.10 | Năm câu kết luận, trong đó “ngành bị giới hạn bởi độ lệch, lương bởi phương sai” | Một câu mở đầu + bảy đoạn theo bảy câu hỏi: bộ mã hóa; Dense và RNN; đa nhiệm (kèm điểm yếu: cỡ đầu RNN khác nhau); cắt bỏ / cắt đoạn; quá khớp; VietJobs-37K; hạn chế có số đo (câu 710 tin test được đưa vào đây) | Viết lại theo câu hỏi nghiên cứu, không lặp bảng |
| 5 | 5.1.1 | Ý VietJobs-37K chỉ có macro-F1; đoạn mốc so sánh | Thêm MAE 5,994; thêm tổng kết bộ mã hóa, đầu mạng, đa nhiệm, cắt đoạn | Tổng kết đủ các nhóm kết quả yêu cầu |
| 5 | 5.1.2 | Bảng 5.1 năm mục tiêu; dòng (2) “CafeBERT cao nhất ở cả hai đầu ra” | Bảng 5.1 sáu mục tiêu; dòng (2) “CafeBERT cao nhất về macro-F1, BamiBERT tương đương” | Khớp 1.6; sửa câu chưa đúng (PhoBERT có MAE thấp nhất ở Dense cắt đoạn và RNN đơn nhiệm) |
| 5 | 5.2.1 | “Nhãn không nhất quán đặt ra một trần. … 0,8079 … 0,1275” | “Hiệu quả phân loại chưa đồng đều giữa các ngành”: F1 0,158–0,903, không đi theo cỡ ngành (0,698; 0,732; 0,570), cặp ngành hay nhầm, cần rà soát ranh giới và chất lượng nhãn bằng nguồn độc lập | Thay bằng hạn chế có bằng chứng từ Bảng 4.12, 4.13. Câu gợi ý về “mất cân bằng lớp” được viết đúng theo số liệu: cỡ lớp không quyết định F1 |
| 5 | 5.2.4 | Hai ý: RNN chạy một lần; đầu lương quá khớp | Bốn ý: thêm “đổi hạt giống ngẫu nhiên”; bộ mã hóa đóng băng; so sánh đơn / đa nhiệm RNN chưa tách bạch (cỡ đầu khác nhau) | Theo các hạn chế yêu cầu giữ và thêm |
| 5 | 5.3 | 9 hướng; hướng 3 “tinh chỉnh … nhắm vào phần độ lệch của bài toán ngành” | 11 hướng, giữ thứ tự theo 5.2: thêm rà soát chất lượng nhãn (hướng 2); cải thiện ngành F1 thấp (hướng 3); đánh giá từng nhóm trường đầu vào (hướng 6); tinh chỉnh bộ mã hóa + so đa nhiệm cùng cỡ đầu (hướng 11) | Bỏ “độ lệch”; thêm các hướng yêu cầu |
| — | Mục lục | 2.4.2, 4.8.1 “Độ lệch và phương sai” | Tên mới | Theo đề mục mới |
| — | Tài liệu tham khảo | [24] Liu & Setiono, [25] Gordon et al., [26] Ng | Xóa [24], [25]; [26] → [24] | Xem mục 4 |

## 3. Bảng, hình và công thức

| Loại | Đối tượng | Thay đổi |
|---|---|---|
| Hình | Hình 4.3 | Vẽ lại không có cột “Mốc tham chiếu (nhãn đa số theo nội dung)”; còn mô hình chốt (train, dev, test), dò tuyến tính và luôn đoán lớp đông nhất (dev). Chú thích mới: “Macro-F1 của mô hình chốt trên train, dev, test và hai mốc cơ sở (dev)”. Tệp: `docs/figures/bv/bv-12c-macro-f1-train-dev-test-khong-tran.png` (script `scripts/t29_figs_483.py`, hàm `fig2`); ảnh đã thay vào bản sao |
| Hình | Hình 4.4–4.12 | Không đổi (không có đường trần hay số IR) |
| Bảng | Bảng 4.9 | Giữ, chỉ sắp lại văn bản quanh bảng |
| Bảng | Bảng 5.1 | Thêm dòng (6), sửa dòng (2)–(5), chú thích “sáu mục tiêu” |
| Công thức | (2.7), (2.8), (2.9) | Đã thêm rồi bỏ lại (2026-12-21, tác giả quyết): định nghĩa khoảng cách train–dev viết bằng lời ở 2.4.2, 4.8.1 nêu số bằng lời |
| Công thức | IR, Inconsistency Count, Accuracy Ceiling | Không có trong Doc dưới dạng công thức (chỉ có văn xuôi ở 4.6, đã xóa) |

Không bảng hay hình nào bị xóa, nên số thứ tự bảng / hình không đổi.

## 4. Tài liệu tham khảo

| Cũ | Mới | Lý do |
|---|---|---|
| [24] H. Liu and R. Setiono, “Feature selection via discretization,” 1997 | Xóa | Chỉ được trích ở đoạn tính tỷ lệ bất nhất (4.6) |
| [25] M. L. Gordon et al., “The disagreement deconvolution…,” 2021 | Xóa | Chỉ được trích ở cùng đoạn đó |
| [26] A. Ng, *Machine Learning Yearning*, 2018 | [24] | Vẫn dùng: 2.4.2 trích cho việc so sai số train với dev |

[1]–[23] giữ nguyên số. Không còn trích dẫn [25] hay [26] trong Doc.

## 5. Xác nhận

Bản sao được xuất ra văn bản và tìm các từ khóa: Inconsistency, Ceiling, trần, 0,8079 / 0.8079,
0,1921, 19,21 %, 80,79 %, 0,8133, 0,7879, 0,1275, 0,1157, nhãn đa số, High Bias, High Variance,
“độ lệch và phương sai”, mốc tham chiếu, Setiono, Gordon, bất nhất, giới hạn accuracy, “độ lệch (bias)”.
Không còn kết quả nào, trừ “phân rã phương sai của log-lương” ở 3.3.3: đó là eta² (tỷ lệ phương sai
giải thích), không liên quan IR. Không còn kết luận nào dựa trên IR hay trần accuracy. Doc không có
Abstract tiếng Anh, và không có phụ lục (đã bỏ ở task 048).

## 6. Tính nhất quán sau khi sửa và các điểm cần tác giả quyết

Mạch lập luận sau khi sửa: Chương 1 nêu năm thách thức từ dữ liệu → Chương 2 định nghĩa khoảng cách
tổng quát hóa (định nghĩa bằng lời) → 4.8.1 dùng đúng định nghĩa đó trên số train / dev / test đã đo → 4.10 trả
lời bảy câu hỏi → 5.1 / 5.2 / 5.3 khớp với 4.10 và Bảng 5.1 khớp sáu mục tiêu ở 1.6.

Các điểm mình đã tự quyết, cần tác giả xem:

1. **Bảng 4.13 và Hình 4.9 (4.8.2) được giữ** (tác giả xác nhận 2026-12-21). Chúng đếm nhóm tin trùng cả 11 cột mà khác nhãn trong
   train, theo từng cặp ngành. Đây không phải IR hay trần, và đoạn văn đã có câu “chưa chứng minh nhãn là
   nguyên nhân”. Nếu tác giả coi phép đếm này là “Inconsistency Count” cần bỏ, phải đổi Bảng 4.13 thành
   bảng cặp ngành bị nhầm nhiều nhất và bỏ Hình 4.9, rồi sửa 5.2.1 và hướng 2 ở 5.3 cho khớp.
2. **Nhãn mềm (4.6) cũng gom nhóm theo tiêu đề, mô tả, yêu cầu.** Đây là cách tạo đích học của thử
   nghiệm (`group_soft_targets` trong `src/vietjobs/dl/extra.py`), không phải cách tính trần, nên được giữ
   và mô tả rõ.
3. **Đóng góp thứ năm (giao thức chống rò rỉ) được giữ** vì có bằng chứng (hai bộ kiểm thử, 188 tin còn
   lộ, MAE 3,480 → 3,488).
4. **Số 3,2 % vẫn có trong Tóm tắt và 1.3.2**, cả hai đều trỏ về 3.3.3; chỉ bỏ ở 1.9.
5. **Số liệu mới được trích (không có thực nghiệm mới):** train của mô hình chốt
   (`artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/metrics_train.json`: macro-F1 0,6976, accuracy
   0,6805, MAE 1,051, R² log 0,970), khoảng cách train–dev của 5 lần chạy Dense đa nhiệm
   (`artifacts/dl-mtl-cafebert-dense-sal17chunk-s4{2..6}/metrics_train.json`, `tasks/047`), và 4/5 lần
   tăng của nhãn mềm (`tasks/T24-tran-nhan-11c.md`).
6. **Cách nói “nhiều khả năng nằm ở các ngành ít tin” ở 4.8.1** là suy luận từ việc accuracy gần như
   không đổi; văn bản ghi rõ chưa chấm F1 từng ngành trên train.
7. **Việc của tác giả trên giao diện Docs:** làm mới DANH MỤC HÌNH (chú thích Hình 4.3 đổi) và DANH MỤC
   BẢNG (chú thích Bảng 5.1 đổi); xem lại ngắt trang quanh 4.8.1 và 4.10 vì độ dài đổi.
8. Ảnh Hình 4.3 mới cũng được tải lên Drive (`hinh-4-3-khong-tran.png`, cùng thư mục, riêng tư) để
   chèn vào bản sao; có thể xóa sau.
