# Dàn ý Chương 3. DỮ LIỆU VÀ HỆ THỐNG ĐỀ XUẤT

Nguồn: Google Doc, revisionId AIABs5802frvfwUC_XKi8Y-LPHLuXaouU33VPvQnCNeI0Hxtn_7XowC5SGzNjssMvw8rlwu2zc2MWBlbtkdU7W4qgHGq8QqMxcBghdLXUSI, đọc ngày 2026-12-09 (bản gốc: chuong-3.goc.txt)

Cách sửa:
- Xóa một dòng ý để bỏ ý đó. Thêm một dòng "- " để thêm ý (không cần mã).
- Kéo dòng lên xuống để đổi thứ tự; kéo sang mục khác để chuyển mục.
- Sửa câu của một ý để đổi nội dung ý đó.
- Ghi dưới đề mục "> Hướng: ..." để đổi cách viết cả mục (gọn hơn, thêm ví dụ, đổi giọng...).
- Ghi dưới một ý "  > ..." để ghi chú riêng cho ý đó.
- Sửa dòng đề mục để đổi tên mục; thêm dòng "## ..." để thêm mục.

> Hướng chung:

## Mở đầu chương
> Hướng:
- [3.0-1] Chương trình bày bộ dữ liệu VietJobs và hệ thống phân loại ngành, ước lượng lương từ tin tuyển dụng tiếng Việt.
- [3.0-2] Thứ tự: nguồn dữ liệu, làm sạch, chuẩn bị văn bản, chia tập; rồi phân tích khám phá (ngành, lương, độ dài văn bản) để giải thích lựa chọn xử lý; cuối cùng kiến trúc hệ thống, phần kế thừa và phần điều chỉnh.

## 3.1. Nguồn dữ liệu và kiểm toán dữ liệu
> Hướng:
- [3.1-1] Đề tài dùng bộ VietJobs của Phạm Dinh, Nguyễn Huy và El-Haj [13].
- [3.1-2] Tệp gốc VietJobs.csv có 48.092 tin và 18 cột, mỗi dòng một tin (nguồn: chưa ghi).
- [3.1-3] Lương tính bằng triệu đồng mỗi tháng.
- [3.1-4] [Bảng 3.1] Các nhóm trường và vai trò: 3 cột văn bản (tiêu đề, mô tả, yêu cầu) làm đầu vào; 8 trường phụ làm đầu vào, nối sau yêu cầu; soft_skills, country, salary bị bỏ; nhãn là category và salary_mid (trung điểm salary_min và salary_max).
- [3.1-5] Cách ghép 11 cột ở mục 3.2.2, cách tính nhãn lương ở mục 3.2.1.
- [3.1-6] Độ đầy đủ trường phụ đo trên 30.279 tin đã làm sạch: địa điểm, kinh nghiệm, hợp đồng có ở mọi tin; bằng cấp 99,09 %, giờ làm 90,99 %, kỹ năng kỹ thuật 86,60 %, ngôn ngữ 21,44 % (nguồn: chưa ghi).
- [3.1-7] Khi ghép đầu vào, trường trống được bỏ qua.

## 3.2. Tiền xử lý dữ liệu
> Hướng:
- [3.2-1] Từ 48.092 tin, làm sạch còn 30.279 tin, gọi là bộ dữ liệu đã làm sạch (nguồn: chưa ghi).
- [3.2-2] Văn bản được đưa về dạng bộ mã hóa đọc, rồi dữ liệu chia thành ba tập; mọi mô hình ở Chương 4 dùng bộ này.

### 3.2.1. Làm sạch dòng và nhãn
> Hướng:
- [3.2.1-1] Ba bước bỏ dòng chạy theo thứ tự; nhãn lương được sửa xen giữa, không bỏ dòng.
- [3.2.1-2] Bước 1 xóa dòng trùng trên cả 18 cột, vì dòng lặp không thêm thông tin và có thể rơi vào cả train lẫn test.
- [3.2.1-3] Bước 1 xóa 385 dòng, còn 47.707 dòng (nguồn: chưa ghi).
- [3.2.1-4] Nhãn lương là trung điểm khoảng lương; 47 tin chỉ ghi một mức (45 chỉ ghi tối đa, 2 chỉ ghi tối thiểu) dùng mức đó cho cả hai đầu (nguồn: chưa ghi).
- [3.2.1-5] Bước 2 bỏ tin xung đột nhãn: giống hệt trên 17 cột không phải nhãn nhưng khác nhãn ngành; bỏ cả nhóm vì không biết nhãn nào đúng.
- [3.2.1-6] Bước 2 bỏ 5.220 tin, còn 42.487 tin (nguồn: chưa ghi).
- [3.2.1-7] Trên chuỗi 11 cột mô hình đọc, train vẫn còn 507 nhóm tin giống hệt nhưng khác nhãn, gồm 1.034 tin, 4,7 % train (nguồn: chưa ghi).
- [3.2.1-8] Ví dụ: hai tin "Chuyên Viên Tư Vấn Tuyển Sinh" cùng nội dung, một tin giáo dục – đào tạo, một tin kinh doanh – bán hàng.
- [3.2.1-9] Đề tài giữ các tin này, không gán lại nhãn, để cải thiện chỉ đến từ mô hình; liên hệ với lỗi ở mục 4.8.1, bốn cách giảm ảnh hưởng ở mục 4.6.
- [3.2.1-10] Bước 3 chỉ giữ tin có công bố lương, vì tin không công bố không có nhãn lương.
- [3.2.1-11] Trên 47.707 tin, 34.093 tin có công bố lương, tức 71,5 % (nguồn: chưa ghi).
- [3.2.1-12] Giữ chung một tập tin cho hai bài toán để cùng dữ liệu học và chấm, và mô hình đa nhiệm (mục 2.2.3) không phải bỏ trống nhãn lương.
- [3.2.1-13] Bước 3 bỏ 12.208 tin, còn 30.279 tin, đủ 16 nhóm ngành (nguồn: chưa ghi).
- [3.2.1-14] Cái giá là phạm vi hẹp lại: tỷ lệ công bố từ 58,6 % (nhóm nghề khác) đến 76,5 % (du lịch – nhà hàng) (nguồn: chưa ghi).
- [3.2.1-15] Ngành càng nhỏ càng ít công bố: Pearson giữa tỷ lệ công bố và log cỡ lớp là 0,610, p = 0,0122 (nguồn: chưa ghi).
- [3.2.1-16] Vì vậy kết quả đề tài chỉ nói về tin có công bố lương.

### 3.2.2. Chuẩn bị văn bản đầu vào
> Hướng:
- [3.2.2-1] Bộ mã hóa tách đơn vị con và tra bảng nhúng học từ văn bản chuẩn hóa; văn bản lệch dạng không gây lỗi mà vỡ thành mảnh hiếm, cho vectơ kém hơn.
- [3.2.2-2] Các bước đưa văn bản về đúng dạng bộ mã hóa đã học, theo thứ tự cố định, không bước nào bỏ dòng.
- [3.2.2-3] [Bảng 3.2] Bảy bước: NFC và gộp khoảng trắng; chuẩn hóa vị trí dấu thanh; mở rộng viết tắt; che số lương; tách từ (chỉ PhoBERT); ghép 11 cột, phúc lợi cuối; tách đơn vị con và chia đoạn.
- [3.2.2-4] Thứ tự bắt buộc: che lương sau mở rộng viết tắt ("8tr" phải thành số trước), và trước tách từ (<SALARY> không bị tách).
- [3.2.2-5] Ba trường chính giữ chữ hoa vì bộ tách token phân biệt hoa thường; trường dạng danh sách đưa về chữ thường.
- [3.2.2-6] Chỉ PhoBERT được tách từ, vì chỉ PhoBERT học trên văn bản đã tách từ (mục 2.1).
- [3.2.2-7] Tiêu đề đứng đầu, phúc lợi đứng cuối, để phần nhận dạng nghề luôn ở đoạn đầu; bước 7 mô tả ở mục 3.4.1.
- [3.2.2-8] Bước 4 chống rò rỉ: rò rỉ là mô hình thấy thông tin lúc dự đoán thật không có; với lương, đường rò là con số lương nhắc lại trong văn bản.
- [3.2.2-9] Rò rỉ không báo lỗi nên chỉ phát hiện bằng kiểm tra riêng; điểm đo khi có rò rỉ không phản ánh khả năng thật.
- [3.2.2-10] Mỗi cột văn bản có bản masked; features.resolve_column là nơi duy nhất quyết định bài toán đọc bản nào; cả hai bài toán đọc chuỗi đã che, kể cả tám trường phụ.
- [3.2.2-11] Phúc lợi là cột nhắc số lương nhiều nhất, ở 10,65 % dòng của tệp gốc 47.707 tin (nguồn: chưa ghi).
- [3.2.2-12] Ràng buộc giữ bằng tests/test_no_leak.py và tests/test_dl_text.py; kiểm tra lại 11 cột bằng biểu thức chính quy cho 0 tin còn số kèm đồng hoặc USD (nguồn: chưa ghi).
- [3.2.2-13] Hạn chế: hàm che bỏ sót số tách hàng nghìn không đơn vị (8.000.000) và số viết tắt m/k (12m).
- [3.2.2-14] Đối chiếu với nhãn chính tin đó, 188/30.279 tin (0,62 %) còn thấy lương của mình: 127 train, 25 dev, 36 test (nguồn: chưa ghi).

### 3.2.3. Phân chia tập dữ liệu
> Hướng:
- [3.2.3-1] Chia hai tầng: train:test = 8:2, rồi train:dev = 9:1, hạt giống 20260826, phân tầng theo nhãn ngành nên cả 16 lớp có ở ba tập.
- [3.2.3-2] Tin đăng lại cùng tiêu đề, mô tả, yêu cầu được xếp chung một tập.
- [3.2.3-3] [Bảng 3.3] Kết quả chia: train 21.801 (72,00 %), dev 2.422 (8,00 %), test 6.056 (20,00 %), mỗi tập 16 lớp (nguồn: chưa ghi).
- [3.2.3-4] Dev dùng chọn mô hình và siêu tham số; test không dùng để chọn, không bị biến đổi, các cấu hình được chấm trên test nhiều nhất một lần từ checkpoint đã lưu.
- [3.2.3-5] Cái giá của tỷ lệ 9:1 là dev mỏng: nhóm nghề khác chỉ có 14 dòng trong dev (nguồn: chưa ghi).
- [3.2.3-6] Phân phối lớp dev và test gần trùng nhau, train lệch khỏi hai tập: χ² = 414,44, p < 0,001 (nguồn: chưa ghi).
- [3.2.3-7] Giải thích kiểm định χ²: p nhỏ nghĩa là khác biệt khó do ngẫu nhiên.
- [3.2.3-8] [Bảng 3.4] Tỷ lệ tin theo tập của sáu ngành lệch nhiều nhất (kinh doanh, du lịch, sản xuất, xây dựng, CNTT, y tế) (nguồn: chưa ghi).
- [3.2.3-9] Tin đăng lại khác biệt giữa các tập: 11.788 tin train có bản đăng lại trong cùng tập, so với 16 ở dev và 186 ở test; đây là một dạng lệch dữ liệu (mục 2.4.3) (nguồn: chưa ghi).
- [3.2.3-10] Lương không lệch: trung vị 13,5 triệu ở cả ba tập (nguồn: chưa ghi).

## 3.3. Phân tích khám phá dữ liệu
> Hướng:
- [3.3-1] Mọi số đo trên 30.279 tin đã làm sạch; ngoại lệ là độ dài token (3.3.4), đo trên train.
- [3.3-2] Mỗi mục con nêu một đặc điểm, con số cho thấy nó, và lựa chọn của đề tài đi theo.

### 3.3.1. Độ lệch lớp
> Hướng:
- [3.3.1-1] [Hình 3.1] Số tin của 16 nhóm ngành.
- [3.3.1-2] Lớn nhất kinh doanh – bán hàng 5.286 tin, nhỏ nhất nông nghiệp – năng lượng – môi trường 183 tin, tỷ lệ 28,9:1 (nguồn: chưa ghi).
- [3.3.1-3] Bốn lớp lớn nhất chiếm 55,5 %, bốn lớp nhỏ nhất 4,0 % (nguồn: chưa ghi).
- [3.3.1-4] Luôn đoán lớp lớn nhất (học train, chấm dev 2.422 tin) cho accuracy 0,1941 nhưng macro-F1 0,0203 (nguồn: chưa ghi).
- [3.3.1-5] Vì vậy độ đo chính là macro-F1 và hàm mất mát có trọng số lớp (mục 2.3.1).

### 3.3.2. Phân bố mức lương
> Hướng:
- [3.3.2-1] 93,0 % tin ghi lương dạng khoảng; nhãn là trung điểm (nguồn: chưa ghi).
- [3.3.2-2] [Bảng 3.5] Thống kê nhãn lương: trung bình 15,57, độ lệch chuẩn 11,86, nhỏ nhất 1, Q1 10,5, trung vị 13,5, Q3 17,5, p90 25, p99 50, lớn nhất 500 (nguồn: chưa ghi).
- [3.3.2-3] Một nửa số tin trả 10,5–17,5 triệu.
- [3.3.2-4] Trung bình cao hơn trung vị vì một số ít tin lương rất cao: 99 % không quá 50 triệu, cao nhất 500 triệu.
- [3.3.2-5] Theo quy tắc IQR, 1.948 tin trên 28 triệu là cao bất thường (nguồn: chưa ghi).
- [3.3.2-6] Hai đầu có 13 tin trên 200 triệu và 115 tin dưới 2 triệu, có thể do nhập sai đơn vị (nguồn: chưa ghi).
- [3.3.2-7] Đề tài giữ nguyên các tin này, giảm ảnh hưởng bằng hàm mất mát (mục 2.3.2).
- [3.3.2-8] [Hình 3.2] Phân bố lệch phải mạnh, hệ số lệch 12,15 (nguồn: chưa ghi).
- [3.3.2-9] [Hình 3.3] Sau log1p hệ số lệch còn 0,04 (nguồn: chưa ghi).
- [3.3.2-10] Vì vậy mô hình học trên log1p của lương rồi đổi ngược về triệu đồng.

### 3.3.3. Lương theo ngành và theo kinh nghiệm
> Hướng:
- [3.3.3-1] [Hình 3.4] Ngành nói rất ít về lương: trung vị các ngành chỉ từ 11 triệu (nhóm nghề khác) đến 17 triệu (CNTT), hộp tứ phân vị chồng nhau gần hết (nguồn: chưa ghi).
- [3.3.3-2] eta² theo 16 ngành = 0,032, ngành giải thích 3,2 % biến thiên log-lương (nguồn: chưa ghi).
- [3.3.3-3] [Hình 3.5] Kinh nghiệm nói nhiều hơn: trung vị tăng đều từ 11 triệu (không yêu cầu) đến 25 triệu (trên 3 năm) (nguồn: chưa ghi).
- [3.3.3-4] Sáu nhóm kinh nghiệm giải thích 19,9 %, gấp 6,2 lần ngành; Spearman giữa số tháng kinh nghiệm và lương là 0,45 (nguồn: chưa ghi).
- [3.3.3-5] Lương gắn với kinh nghiệm chặt hơn ngành, nhưng đây là liên hệ quan sát, chưa cho biết trường kinh nghiệm giúp mô hình đến đâu.
- [3.3.3-6] Trường kinh nghiệm nằm trong chuỗi 11 cột mô hình đọc (Bảng 3.1).

### 3.3.4. Độ dài văn bản và tỷ lệ bị cắt theo từng bộ mã hóa
> Hướng:
- [3.3.4-1] Mỗi bộ mã hóa có độ dài tối đa; chuỗi dài hơn mặc định bị cắt đuôi.
- [3.3.4-2] [Bảng 3.6] Độ dài chuỗi 11 cột của 21.801 tin train đo bằng bộ tách token của từng bộ mã hóa: độ dài tối đa, trung vị, p95, lớn nhất, % tin dài hơn, % token giữ nếu cắt, số đoạn trung bình (PhoBERT 256/67,4 %/78,4 %/1,72; CafeBERT và XLM-R 512/18,7 %/94,8 %/1,19; ViSoBERT 512/17,3 %/94,9 %/1,18; BamiBERT 1024/0,24 %/99,9 %/1,00) (nguồn: chưa ghi).
- [3.3.4-3] Nếu cắt bỏ, PhoBERT mất đuôi 67,4 % tin, chỉ giữ 78,4 % token; CafeBERT mất đuôi 18,7 % tin.
- [3.3.4-4] Phần đuôi là các trường phụ như kinh nghiệm, ngôn ngữ, phúc lợi (mục 3.2.2).
- [3.3.4-5] Cắt bỏ không công bằng giữa các bộ mã hóa vì bộ giới hạn ngắn mất nhiều văn bản hơn.
- [3.3.4-6] Vì vậy đề tài chia tin dài thành nhiều đoạn (mục 2.1.4) cho cả năm bộ mã hóa; so sánh hai cách trên dev ở mục 4.4.4.

### 3.3.5. Từ đặc trưng của tiêu đề theo ngành
> Hướng:
- [3.3.5-1] Mục kiểm tra xem riêng tiêu đề có đủ phân biệt ngành không.
- [3.3.5-2] Cách đo: với mỗi từ trong tiêu đề đã tách từ, lấy tỷ lệ tin của ngành có từ đó trừ tỷ lệ ở các ngành còn lại; chỉ tính từ có trong ít nhất 20 tiêu đề của ngành.
- [3.3.5-3] [Bảng 3.7] Ba từ đặc trưng nhất của mỗi ngành, kèm % trong ngành / % ở ngành khác (nguồn: chưa ghi).
- [3.3.5-4] Nhiều ngành có từ riêng rõ: 69 % tiêu đề kế toán chứa "kế toán", ở ngành khác chỉ 1 %.
- [3.3.5-5] Bốn ngành lớn (du lịch, kinh doanh, sản xuất, logistics) có từ dẫn đầu hoặc gần đầu là "nhân viên", có trong hơn 40 % tiêu đề ngành khác.
- [3.3.5-6] Từ riêng của du lịch – nhà hàng là "bán", "cửa hàng", vốn là từ bán hàng; CNTT có từ dẫn đầu "thiết kế", trùng ngành thiết kế – nghệ thuật; nhóm nghề khác không có từ riêng.
- [3.3.5-7] Với ngành lớn và gần nhau, tiêu đề một mình không đủ; du lịch, kinh doanh, sản xuất cũng là ba ngành của các cặp nhầm nhiều nhất trên dev (mục 4.8.1).
- [3.3.5-8] Vì vậy mô hình đọc cả mô tả, yêu cầu và tám trường phụ.

## 3.4. Mô tả hệ thống
> Hướng:

### 3.4.1. Kiến trúc tổng thể
> Hướng:
- [3.4.1-1] Hệ thống nhận một tin thô, trả về nhóm ngành (16 nhóm) và mức lương (triệu đồng/tháng), qua bốn khối theo thứ tự.
- [3.4.1-2] Khối 1, tiền xử lý: các bước ở Bảng 3.2, ra chuỗi 11 cột đã che lương.
- [3.4.1-3] Khối 2, bộ mã hóa đóng băng: CafeBERT chia đoạn 512 token, mỗi token một vectơ 1024 chiều lấy trung bình bốn lớp ẩn cuối; token các đoạn nối liền; vectơ tính một lần và lưu lại.
- [3.4.1-4] Khối 3, thân RNN dùng chung: SpatialDropout 0,2; hai nhánh song song BiGRU và BiLSTM 256 nút mỗi chiều; sau mỗi nhánh Conv1D cửa sổ 3, 64 kênh, GELU; gộp trung bình và cực đại bỏ qua phần đệm; ghép thành vectơ 256 chiều.
- [3.4.1-5] Khối 4, hai đầu ra: LayerNorm, FC 256 nút GELU, dropout 0,3, lớp ra 16 giá trị cho ngành và một giá trị log1p lương; lương quy đổi ngược về triệu đồng.
- [3.4.1-6] Hàm mất mát (2.1) với trọng số lớp và trọng số khoảng lương (mục 2.3); sai số lương chỉ tính trên tin có công bố; siêu tham số ở mục 4.2.
- [3.4.1-7] Mỗi đầu giữ trọng số ở epoch tốt nhất riêng trên dev: đầu ngành epoch 19 theo macro-F1, đầu lương epoch 78 theo MAE (nguồn: chưa ghi).

### 3.4.2. Phần kế thừa
> Hướng:
- [3.4.2-1] Đề tài kế thừa hai thành phần.
- [3.4.2-2] Năm bộ mã hóa PhoBERT, CafeBERT, ViSoBERT, XLM-R, BamiBERT (mục 2.1) dùng nguyên trọng số công bố, không huấn luyện lại.
- [3.4.2-3] Đầu mạng BiGRU‖BiLSTM→CNN của Tran, Vo và Luu [14], vốn dùng dự đoán chức danh từ mô tả công việc tiếng Việt.
- [3.4.2-4] Giữ cách ghép hai nhánh song song, lớp tích chập sau mỗi nhánh, và hai phép gộp trung bình, cực đại (mục 2.2.2).

### 3.4.3. Phần cải tiến
> Hướng:
- [3.4.3-1] Đề tài thêm bốn thay đổi, mỗi thay đổi xuất phát từ một đặc điểm dữ liệu đo ở 3.2 và 3.3.
- [3.4.3-2] Thay đổi 1, học đa nhiệm: một thân dùng chung, hai đầu ra (mục 2.2.3), vì hai bài toán đọc cùng tin và cùng 30.279 tin.
- [3.4.3-3] Thay đổi 2, che lương chống rò rỉ, vì phúc lợi nhắc số lương ở 10,65 % dòng tệp gốc; hàm che còn sót 0,62 % tin (mục 3.2.2).
- [3.4.3-4] Thay đổi 3, chia đoạn thay vì cắt bỏ (mục 2.1.4), vì với CafeBERT 18,7 % tin train dài hơn 512 token (Bảng 3.6).
- [3.4.3-5] Thay đổi 4, hàm mất mát: trọng số lớp hiệu dụng và làm mịn nhãn cho ngành; log1p, SmoothL1, trọng số khoảng lương cho lương (mục 2.3), vì lệch lớp 28,9:1 và hệ số lệch lương 12,15.
- [3.4.3-6] [Bảng 3.8] So kế thừa và cải tiến theo sáu thành phần: bộ mã hóa, đầu vào, tin dài, đầu mạng, bài toán, hàm mất mát (α = 5, công thức 2.1).
