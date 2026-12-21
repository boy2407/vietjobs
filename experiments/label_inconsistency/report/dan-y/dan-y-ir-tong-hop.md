# Dàn ý chỉnh sửa: bất nhất nhãn và giới hạn accuracy khi bổ sung từng nhóm trường đầu vào

Nguồn: Google Doc (xuất 2026-12-21, sửa lần cuối 2026-12-21T03:08:07Z), bản gốc `../doc/doc.txt`. Số liệu: `../../results/ir_results.csv`, `ir_step_deltas.csv`, `group_size_distribution.csv` (họ `M_model_input`, chạy 2026-12-21). Bản này gộp và thay năm tệp `chuong-N.md` cùng thư mục ở những ý về IR.

Mục tiêu của phần bổ sung: so sánh mức bất nhất nhãn và giới hạn accuracy khi lần lượt thêm từng nhóm trường: tiêu đề → mô tả → yêu cầu → tám trường phụ → tách token.

Ký hiệu: [thêm] ý mới · [sửa] đổi nội dung · [chuyển] dời chỗ · [bỏ] xóa · [giữ] không đổi.

> Chờ tác giả quyết trước khi viết:
> 1. Số ba trường dùng thống nhất: 0,8107 (họ M, cùng tiền xử lý với mô hình, đề xuất) hay 0,8079 (họ A, số cũ).
> 2. Dùng lại 507 nhóm / 1.034 tin ở Chương 3 (đang nằm trong danh sách bỏ ngày 2026-12-09).
> 3. Số mục: IR thành 3.3.6 (từ đặc trưng thành 3.3.7); lý thuyết thành 2.4.4 (chiến lược trực giao thành 2.4.5).

## Tổng quan các chỗ thay đổi

| Chương | Mục | Loại | Vai trò trong mạch so sánh |
|---|---|---|---|
| 1 | 1.2, 1.5, 1.9 | sửa | Nêu vấn đề, hẹn đo ở 3.3.6; không dùng kết quả mô hình |
| 2 | 2.4.4 (mới), 2.4.2, 2.4.3 | thêm, sửa | Công thức IR, trần, độ phủ trùng, IR có điều kiện, tính đơn điệu |
| 3 | 3.3.6 (mới) | thêm | Phép so sánh chính: năm cấu hình, từng bước thêm trường |
| 4 | 4.6, 4.8.1, 4.10 | sửa, chuyển | Dùng kết quả 3.3.6 để đọc khoảng cách của mô hình |
| 5 | 5.1.1, 5.2.1, 5.3 | sửa, thêm | Một câu kết quả, hạn chế có phạm vi, hai hướng mới |

## Chương 1. TỔNG QUAN

### 1.2. Vấn đề nhãn ngành nghề nhiễu và tin không công bố lương
- [1.2-1] [giữ] Cùng loại công việc mang nhãn khác nhau tùy người đăng; ví dụ 75 tin "kinh doanh bất động sản".
- [1.2-2] [thêm] Mức bất nhất này và việc nó thay đổi theo số trường đầu vào được đo ở mục 3.3.6. Không nêu công thức.

### 1.5. Những thách thức của đề tài
- [1.5-1] [bỏ] 105 lần nhầm của mô hình chốt (kết quả cuối, không phải thách thức có trước).
- [1.5-2] [thêm] Cùng nội dung công việc có thể mang nhiều nhãn; khi đó một phần lỗi đến từ dữ liệu, nên cần đo mức bất nhất trước khi đọc kết quả.

### 1.6. Mục tiêu của đề tài
- [1.6-1] [giữ] Năm mục tiêu. Đề xuất không thêm mục tiêu (6), để phần IR không lấn trọng tâm so sánh mô hình.

### 1.9. Những đóng góp của đề tài
- [1.9-1] [sửa] Thay "trần accuracy 0,8079 (mục 4.6)" bằng: mức bất nhất nhãn đo theo từng nhóm trường; với ba trường chính, ít nhất 18,93 % tin trái nhãn với một tin cùng nội dung và bộ đoán chỉ đọc ba trường không vượt accuracy 0,8107 (mục 3.3.6).

## Chương 2. CƠ SỞ LÝ THUYẾT

### 2.4.2. Độ lệch và phương sai
- [2.4.2-1] [sửa] Khoảng từ trần thực nghiệm (2.4.4) tới điểm train là chỉ báo gần đúng cho độ lệch, không phải độ lệch lý thuyết. Bỏ "điểm cao nhất mà nhãn hiện có cho phép".

### 2.4.3. Phân tích lỗi, nhãn sai và lệch dữ liệu
- [2.4.3-1] [sửa] "trần do nhãn được đo ở mục 4.6" → "mức bất nhất của nhãn được đo ở mục 3.3.6".

### 2.4.4. Mức độ bất nhất nhãn và giới hạn accuracy thực nghiệm (mới)
> Hướng: không có số VietJobs. Văn bản nháp ở `../huong-dan-chinh-sua.md` mục 4.1.
- [2.4.4-1] [thêm] Nhãn nhiễu; nhãn bất nhất (cùng đầu vào, khác nhãn); bất nhất không đồng nghĩa với sai [27].
- [2.4.4-2] [chuyển từ 4.6] Gom nhóm theo tập đặc trưng; (2.7) IC_g = N_g − max_c n_{g,c}; (2.8) IR = Σ IC_g / N [24].
- [2.4.4-3] [chuyển từ 4.6] (2.9) Acc_max = 1 − IR; chứng minh ngắn bộ đoán đa số là tốt nhất trong các bộ tất định [25]; ghi rõ là hệ quả đề tài suy ra.
- [2.4.4-4] [thêm] (2.10) Độ phủ trùng = số mẫu thuộc nhóm ≥ 2 mẫu / N. (2.11) IR có điều kiện = Σ IC_g của nhóm ≥ 2 / số mẫu thuộc nhóm ≥ 2; không xác định khi không có nhóm lặp.
- [2.4.4-5] [thêm] (2.12) IR = độ phủ trùng × IR có điều kiện. IR thấp vì nhãn nhất quán hay vì ít mẫu để so được tách bằng hai thừa số này.
- [2.4.4-6] [thêm] Thêm đặc trưng chỉ chia nhỏ nhóm: IR không tăng, Acc_max không giảm (max của tổng ≤ tổng các max). Độ phủ trùng có thể giảm mạnh.
- [2.4.4-7] [thêm] Giới hạn: tin duy nhất có IC = 0; đo trên chính tập, không phải sai số Bayes [28]; chỉ là giới hạn accuracy, không suy ra trần macro-F1.

## Chương 3. DỮ LIỆU VÀ HỆ THỐNG ĐỀ XUẤT

### 3.3. Phân tích khám phá dữ liệu
- [3.3-1] [sửa] Câu phạm vi: thêm ngoại lệ, mục 3.3.6 đo trên train (21.801 tin).

### 3.3.6. Bất nhất nhãn và giới hạn accuracy theo nhóm trường đầu vào (mới)
> Hướng: đây là phép so sánh chính. Viết liền, theo trình tự mục đích → thiết kế → bảng → từng bước thêm trường → độ phủ trùng → chọn mốc → giới hạn.

Mục đích và thiết kế
- [3.3.6-1] [thêm] Mục đích: so sánh mức bất nhất nhãn và giới hạn accuracy khi thêm lần lượt từng nhóm trường; từ đó chọn tập trường để đánh giá độ nhất quán của nhãn.
- [3.3.6-2] [thêm] Thiết kế: train 21.801 tin, không đọc dev, test, không bỏ tin trùng; tiền xử lý của mô hình chốt (che lương, không tách từ); năm cấu hình lồng nhau: tiêu đề; + mô tả; + yêu cầu; + tám trường phụ; chuỗi 11 trường sau tách token CafeBERT (cắt đoạn 512, không bỏ token); gom khi giống hệt; công thức (2.7)–(2.12).

Kết quả
- [3.3.6-3] [thêm] [Bảng 3.x] Năm cấu hình: số nhóm, nhóm 1 tin, độ phủ trùng, nhóm nhiều nhãn, IR, trần accuracy, IR có điều kiện.

  | Cấu hình | Nhóm | Nhóm 1 tin | Độ phủ trùng | Nhóm nhiều nhãn | IR | Trần | IR có điều kiện |
  |---|---|---|---|---|---|---|---|
  | Tiêu đề | 7.984 | 4.312 | 80,22 % | 3.038 | 30,12 % | 69,88 % | 37,55 % |
  | + mô tả | 15.757 | 11.046 | 49,33 % | 3.977 | 21,28 % | 78,72 % | 43,14 % |
  | + yêu cầu | 16.488 | 12.196 | 44,06 % | 3.624 | 18,93 % | 81,07 % | 42,97 % |
  | + tám trường phụ | 21.175 | 20.570 | 5,65 % | 507 | 2,38 % | 97,62 % | 42,16 % |
  | Tách token | 21.174 | 20.568 | 5,66 % | 507 | 2,38 % | 97,62 % | 42,09 % |

- [3.3.6-4] [thêm] [Bảng 3.y] Thay đổi qua từng bước thêm trường (`ir_step_deltas.csv`):

  | Bước | Δ nhóm 1 tin | Δ độ phủ trùng | Δ IR | Δ trần | Δ IR có điều kiện |
  |---|---|---|---|---|---|
  | + mô tả | +6.734 | −30,89 điểm | −8,84 điểm | +8,84 điểm | +5,59 điểm |
  | + yêu cầu | +1.150 | −5,27 điểm | −2,35 điểm | +2,35 điểm | −0,18 điểm |
  | + tám trường phụ | +8.374 | −38,41 điểm | −16,55 điểm | +16,55 điểm | −0,81 điểm |
  | Tách token | −2 | +0,01 điểm | 0 | 0 | −0,07 điểm |

- [3.3.6-5] [thêm] [Hình 3.x, 3.y, tùy chọn] IR và độ phủ trùng theo cấu hình. Bỏ nếu hai bảng đã đủ.

Nhận xét theo từng bước
- [3.3.6-6] [thêm] Tiêu đề: 80,22 % tin có tiêu đề trùng; IR có điều kiện thấp nhất (37,55 %) vì các nhóm lớn (tới 479 tin) gộp nhiều tin cùng một tiêu đề phổ biến.
- [3.3.6-7] [thêm] Thêm mô tả là bước giảm IR nhiều nhất trong ba trường chính (−8,84 điểm), nhưng độ phủ cũng mất 30,89 điểm; IR có điều kiện tăng lên 43,14 %, nghĩa là các nhóm còn lại không nhất quán hơn.
- [3.3.6-8] [thêm] Thêm yêu cầu chỉ giảm IR 2,35 điểm; IR có điều kiện gần như không đổi.
- [3.3.6-9] [thêm] Thêm tám trường phụ: thêm 8.374 nhóm 1 tin, độ phủ còn 5,65 %, IR còn 2,38 %, trần 97,62 %; IR có điều kiện chỉ giảm 0,81 điểm.
- [3.3.6-10] [thêm] Tách token không đổi kết quả: gộp đúng một cặp chuỗi, IR không đổi.

Độ phủ trùng và cỡ nhóm
- [3.3.6-11] [thêm] Theo (2.12): ba trường 44,06 % × 42,97 % = 18,93 %; 11 trường 5,65 % × 42,16 % = 2,38 %. IR giảm gần như hoàn toàn do độ phủ giảm, không do nhãn nhất quán hơn.
- [3.3.6-12] [thêm] Ở ba trường, 12.196 tin (55,94 %) không có bản trùng nên được tính là đoán đúng; trần thật có thể thấp hơn 0,8107.
- [3.3.6-13] [thêm] Nhóm lặp rất nhỏ: ở ba trường, 3.546 trên 4.292 nhóm lặp (82,6 %) chỉ có 2 tin; ở 11 trường là 586 trên 605 (96,9 %) (`group_size_distribution.csv`).

Chọn mốc
- [3.3.6-14] [thêm] Cách hiểu khác: tám trường phụ có thể tách được tin khác nghề thật; số liệu không phân biệt được với trường hợp tin đăng lại khác địa điểm, phúc lợi. Bước làm sạch 17 cột (3.2.1) đã kéo thấp sẵn IR ở 11 trường.
- [3.3.6-15] [thêm] Ba trường chính là cấu hình dùng để đánh giá độ nhất quán: còn 44,06 % tin so được, IR có điều kiện ngang 11 trường. Trần 0,8107 là giới hạn của bộ đoán chỉ đọc ba trường.
- [3.3.6-16] [thêm] Trần đúng với đầu vào mô hình chốt là 0,9762, nhưng gần như không ràng buộc vì 94,35 % tin không có bản trùng.

Giới hạn
- [3.3.6-17] [thêm] Tin duy nhất có IC = 0; bất nhất không đồng nghĩa với sai; IR phụ thuộc tập trường; đo trên train, không phải giới hạn trên dữ liệu mới; không suy ra trần macro-F1.

### 3.3.7. Từ đặc trưng của tiêu đề theo ngành
- [3.3.7-1] [giữ] Đổi số từ 3.3.6, nội dung giữ nguyên.

## Chương 4. CÀI ĐẶT THỬ NGHIỆM VÀ KẾT QUẢ

### 4.6. Thử nghiệm xử lý nhãn nhiễu
- [4.6-1] [giữ] Thiết lập, ngưỡng +0,01, Bảng 4.9, nhãn mềm +0,0004 không qua ngưỡng, giải thích [21]–[23].
- [4.6-2] [thêm] Động cơ: khoảng 43 % tin trong các nhóm cùng nội dung trái nhãn đa số (3.3.6).
- [4.6-3] [chuyển sang 2.4.4 và 3.3.6] Đoạn Liu và Setiono, 0,8079, lập luận [25].
- [4.6-4] [chuyển sang 4.8.1] Macro-F1 0,8133 / 0,7879 theo cách phá hòa.

### 4.8.1. Sai số trên train và khả năng tổng quát hóa (đổi tên)
- [4.8.1-1] [sửa] Hai khoảng cách theo [26] là chỉ báo, không phải độ lệch, phương sai lý thuyết.
- [4.8.1-2] [thêm] [Bảng mới] Khoảng tới trần theo từng mốc của 3.3.6: accuracy train 0,6805; tiêu đề 0,6988 (khoảng 0,0183); + mô tả 0,7872 (0,1067); ba trường 0,8107 (0,1302); 11 trường 0,9762 (0,2957). Khoảng train–dev 0,0029 accuracy, 0,0550 macro-F1.
- [4.8.1-3] [sửa] Ở mọi mốc từ hai trường trở lên, khoảng tới trần lớn hơn khoảng train–dev nhiều lần: phần sai ngành nằm chủ yếu trên train.
- [4.8.1-4] [sửa] Mốc tiêu đề (0,6988) chỉ cao hơn train 0,0183: mô hình đọc 11 trường mà accuracy train gần bằng bộ đoán chỉ đọc tiêu đề.
- [4.8.1-5] [sửa] Macro-F1 0,8133 chỉ là điểm tham chiếu cho Hình 4.3; chú thích Hình 4.3 sửa tương ứng.
- [4.8.1-6] [sửa] Lương: MAE dev gấp 3,3 lần train, dấu hiệu quá khớp.
- [4.8.1-7] [giữ] Epoch, checkpoint riêng, Hình 4.4–4.7, độ dao động Dense.
- [4.8.1-8] [thêm] Mô hình chốt chạy một lần; chưa có khoảng tin cậy theo seed.

### 4.8.2. Lỗi phân loại
- [4.8.2-1] [giữ] 507 nhóm / 1.034 tin; thêm trỏ sang 3.3.6 (cùng phép đo, cấu hình 11 trường).

### 4.10. Thảo luận
- [4.10-1] [sửa] Phần sai ngành nằm chủ yếu trên train; lương có dấu hiệu quá khớp.
- [4.10-2] [thêm] Thêm trường làm IR giảm chủ yếu vì độ phủ giảm; IR có điều kiện giữ 42–43 % từ hai trường trở lên.
- [4.10-3] [thêm] Nhãn bất nhất giải thích một phần lỗi, nhưng mô hình còn cách trần ba trường 0,1302 trên train.
- [4.10-4] [thêm] Chưa có thực nghiệm bỏ từng nhóm trường khi huấn luyện; không kết luận tám trường phụ giúp hay không giúp phân loại ngành.

## Chương 5. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

### 5.1.1. Kết quả đạt được
- [5.1.1-1] [thêm] Một câu: khi thêm từng nhóm trường, IR giảm từ 30,12 % xuống 2,38 % nhưng chủ yếu do độ phủ trùng giảm; trong các nhóm còn so được, khoảng 42–43 % tin trái nhãn đa số.

### 5.2.1. Nhãn ngành
- [5.2.1-1] [giữ] Nhóm nghề khác; các ngành gần nhau (105 lỗi).
- [5.2.1-2] [sửa] Trần phụ thuộc tập trường: 0,8107 với ba trường, 0,9762 với 11 trường nhưng chỉ 5,65 % tin so được. Bỏ "mức cao nhất mà dữ liệu cho phép" và "cách mốc này 0,1275".

### 5.3. Hướng phát triển
- [5.3-1] [sửa] Hướng 3: "phần sai trên train" thay "phần độ lệch".
- [5.3-2] [thêm] Kiểm tra thủ công một mẫu nhóm xung đột, đo đồng thuận hai người gán nhãn.
- [5.3-3] [thêm] Huấn luyện bỏ lần lượt từng nhóm trường phụ để đo đóng góp cho bài toán ngành.

## Tài liệu tham khảo
- [thêm] [27] Frénay & Verleysen 2014; [28] Ishida et al. 2023 (đã đọc, xem `../huong-dan-chinh-sua.md` mục 3).
