[← Phần đầu](01-phan-dau.md) · [Bảng điều khiển](00-index.md) · [Chương 2 →](03-chuong-2-tong-quan.md)

# CHƯƠNG 1. TỔNG QUAN

## 1.1. Bối cảnh thị trường tuyển dụng trực tuyến ở Việt Nam

Thị trường tuyển dụng trực tuyến tại Việt Nam vận hành theo cơ chế đăng tin gần như tự do. Nhà tuyển dụng tự nhập tiêu đề, tự viết mô tả công việc và yêu cầu ứng viên. Họ cũng tự chọn ngành nghề trong một danh sách thả xuống, và tự quyết định có ghi mức lương hay không.

Với người tìm việc, hai thông tin quan trọng nhất của một tin tuyển dụng là công việc thuộc ngành nào và được trả bao nhiêu. Cả hai thông tin này đều do người đăng tin tự khai, không qua kiểm tra. Vì vậy, khi dữ liệu tuyển dụng được thu thập ở quy mô lớn, chất lượng của chính hai trường này trở thành vấn đề.

## 1.2. Vấn đề nhãn ngành nghề nhiễu và tin không công bố lương

Thứ nhất, nhãn ngành nghề không nhất quán. Cùng một loại công việc có thể mang nhãn ngành khác nhau tùy người đăng. Trong dữ liệu đã làm sạch (30.279 tin), 75 tin có tiêu đề chứa cụm “kinh doanh bất động sản”. 33 tin trong số đó mang nhãn kinh doanh – bán hàng, 29 tin mang nhãn xây dựng – bất động sản, số còn lại rơi vào tài chính và marketing. Tương tự, 5 tin có tiêu đề chứa “quản trị website”: 3 tin được gán vào nhóm nghề khác, 2 tin vào marketing. Mô hình học từ dữ liệu này sẽ học cả sự không nhất quán đó.

Thứ hai, hơn một phần tư số tin không công bố mức lương. Đo trên tệp gốc 47.707 tin sau khi loại trùng, tỷ lệ tin có công bố lương là 71,5 %, tức 28,5 % số tin để trống (mục 3.3.4).

Thứ ba, việc thiếu lương không xảy ra ngẫu nhiên. Trên tệp gốc, tỷ lệ công bố lương dao động từ 58,6 % đến 76,5 % tùy ngành. Ngành càng ít tin thì càng ít công bố lương. Các ngành nhỏ vì vậy vừa có ít mẫu để học phân loại, vừa có ít nhãn hơn cho bài toán lương.

Tự động phân loại ngành nghề và ước lượng mức lương từ chính nội dung văn bản của tin đăng vì vậy có ý nghĩa thực tiễn. Nó trả lại cho người tìm việc một điểm tham chiếu mà thị trường không tự cung cấp.

## 1.3. Mô tả bài toán

Đề tài giải quyết hai bài toán trên cùng một đầu vào là văn bản của một tin tuyển dụng tiếng Việt: phân loại ngành nghề và ước lượng mức lương. Hai bài toán được huấn luyện riêng trước, rồi cùng nhau trong một mô hình đa nhiệm.

### 1.3.1. Phân loại văn bản tin tuyển dụng

Phân loại ngành nghề là một trường hợp của phân loại văn bản đa lớp: gán một tin vào đúng một trong 16 nhóm ngành. Bài toán này khác phân loại tin tức hay cảm xúc ở ba điểm. Nhãn do người đăng tin tự chọn chứ không do chuyên gia gán, nên nhiễu nhãn là bản chất của dữ liệu. Ranh giới giữa các lớp mờ một cách hợp lệ: “Nhân viên kinh doanh cho khách sạn” có thể thuộc kinh doanh hoặc du lịch – nhà hàng – khách sạn. Phân bố lớp lệch nặng: lớp lớn nhất có số tin gấp nhiều lần lớp nhỏ nhất (mục 1.5).

### 1.3.2. Ước lượng mức lương từ văn bản

Ước lượng mức lương là bài toán hồi quy trên đầu vào văn bản. Phân bố lương lệch phải rất nặng: trên dữ liệu đã làm sạch, hệ số lệch của lương thô là 12,15 (mục 3.3.2). Nhãn tự nó đã là xấp xỉ: 93,0 % tin có lương công bố một khoảng chứ không phải một con số. Nhãn ngành chỉ giải thích 3,2 % biến thiên của log-lương (mục 3.3.3), nên mô hình phải đọc tín hiệu lương từ chính văn bản.

### 1.3.3. Đầu vào

Một tin tuyển dụng gồm ba trường văn bản chính: tiêu đề (job\_title); mô tả công việc (description); và yêu cầu ứng viên (requirements\_text). Tám trường phụ có nhãn được ghép vào sau phần yêu cầu: địa điểm, bằng cấp, kỹ năng kỹ thuật, ngôn ngữ, kinh nghiệm, giờ làm, hợp đồng và phúc lợi. Tổng cộng mô hình đọc 11 cột. Mọi con số lương trong văn bản được che trước khi đưa vào mô hình, để mô hình không đọc được đáp án ngay trong đầu vào.

### 1.3.4. Đầu ra

Bài toán phân loại trả về một trong 16 nhóm ngành; thước đo chính là macro-F1. Bài toán lương trả về một số thực, đơn vị triệu đồng mỗi tháng; thước đo chính là MAE, kèm R² trên thang log. Biến mục tiêu là trung điểm của khoảng lương ghi trong tin. Trước khi huấn luyện, lương được biến đổi thành y = ln(1 + lương). Khi tính MAE, dự đoán được đổi ngược về triệu đồng.

### 1.3.5. Ví dụ minh họa

Đầu vào: tiêu đề “Nhân Viên Kinh Doanh Bất Động Sản”; mô tả “Tìm kiếm khách hàng tiềm năng, tư vấn sản phẩm căn hộ...”; yêu cầu “Tốt nghiệp Cao đẳng trở lên, có 2 năm kinh nghiệm...”.

Đầu ra: một nhóm ngành và một mức lương ước lượng tính bằng triệu đồng mỗi tháng.

Ví dụ này cho thấy bài toán không tầm thường. Ngay trong dữ liệu, các tin có tiêu đề này chia gần đều giữa nhãn kinh doanh và nhãn xây dựng – bất động sản (mục 1.2). Còn “2 năm kinh nghiệm” là một tín hiệu lương nằm trong văn bản, không nằm trong nhãn ngành.

## 1.4. Các công trình liên quan

Đề tài dùng các mô hình ngôn ngữ họ BERT làm bộ mã hóa vì hướng này đã được đánh giá trên văn bản tiếng Việt. Nguyễn Thanh Luân, Nguyễn Văn Kiệt và Nguyễn Lưu Thùy Ngân [19] xây dựng bộ đánh giá SMTCE gồm bốn bài phân loại bình luận mạng xã hội tiếng Việt và so sánh bảy mô hình họ BERT được tinh chỉnh. Trên cả bốn bộ, mô hình đứng đầu đều là mô hình đơn ngữ tiếng Việt; ví dụ PhoBERT đạt macro-F1 65,44 % trên VSMEC, so với 59,74 % của kết quả gốc. Trong nhóm đa ngữ, chỉ XLM-R theo kịp. Các tác giả cũng lưu ý mô hình đơn ngữ không thắng ở mọi bài toán. Vì vậy đề tài không chọn sẵn một mô hình, mà so sánh cả bộ mã hóa đơn ngữ lẫn đa ngữ trên cùng dữ liệu tin tuyển dụng.

Hai công trình gần với đề tài nhất là hai công trình dự đoán nghề và lương từ tin tuyển dụng tiếng Việt.

Bộ dữ liệu của đề tài được công bố bởi Phạm Dinh, Nguyễn Huy và El-Haj [13]: 48.092 tin tuyển dụng thu thập từ TopCV, thuộc 16 nhóm ngành, phủ 34 tỉnh thành. Bài báo đánh giá cả hai bài toán phân loại nhóm ngành và ước lượng lương, nhưng chỉ bằng các mô hình ngôn ngữ lớn sinh văn bản (Qwen2.5-7B, Llama-SEA-LION-v3-8B và một số mô hình khác) ở các chế độ zero-shot, few-shot và tinh chỉnh LoRA. Kết quả tốt nhất cho phân loại là macro-F1 0,42. Khi chỉ tinh chỉnh trên VietJobs, kết quả tốt nhất cho ước lượng lương là RMSE 10,60 triệu và R² 0,17. Đầu vào của bài lương chỉ gồm chức danh, loại hợp đồng, địa điểm, quốc gia và kinh nghiệm, không gồm mô tả công việc. Bài báo không có mốc so sánh từ bộ mã hóa như PhoBERT, và chia dữ liệu theo tỷ lệ 80/10/10, khác với đề tài, nên các con số không so sánh trực tiếp được.

Tran, Vo và Luu [14] dự đoán chức danh từ mô tả công việc tiếng Việt dưới dạng phân loại đa nhãn với 68 chức danh. Họ dùng đầu mạng hai nhánh BiGRU và BiLSTM, mỗi nhánh có một lớp tích chập, trên các bộ mã hóa mBERT, XLM-R, PhoBERT và DistilBERT. Kết quả tốt nhất thuộc về mBERT, với F1 62,20 % trên tập dev và 47,44 % trên tập test. Đầu RNN của đề tài kế thừa kiến trúc này.

Chưa công trình nào trong ba công trình trên huấn luyện chung một mô hình cho cả nhóm ngành lẫn mức lương, so sánh năm bộ mã hóa ở chế độ đóng băng, hay đọc văn bản mô tả để ước lượng lương trên bộ dữ liệu VietJobs. Đề tài nhắm vào khoảng trống đó.

## 1.5. Những thách thức của đề tài

Dữ liệu lệch lớp mạnh: lớp lớn nhất (kinh doanh – bán hàng, 5.286 tin trên dữ liệu đã làm sạch) gấp 28,9 lần lớp nhỏ nhất (nông nghiệp – năng lượng – môi trường). Một mô hình nghiêng về các lớp lớn có thể có accuracy cao hơn hẳn macro-F1, vì các lớp nhỏ bị bỏ rơi; vì vậy đề tài dùng macro-F1 làm độ đo chính.

Nội dung các nhóm ngành chồng lấn nhau: nhiều tin thuộc các ngành khác nhau mô tả những công việc rất giống nhau. Trong tiêu đề, từ “nhân viên” đứng đầu hoặc gần đầu ở bốn ngành lớn là du lịch – nhà hàng, kinh doanh – bán hàng, sản xuất – lao động phổ thông và logistics – vận tải, đồng thời có mặt trong hơn 40 % tiêu đề của các ngành khác; nhóm nghề khác không có từ đặc trưng riêng nào (mục 3.3.6). Cùng một tiêu đề cũng có thể mang các nhãn ngành khác nhau (mục 1.2).

Tin dài hơn giới hạn đầu vào của bộ mã hóa: sau khi ghép 11 cột, với giới hạn 256 token, PhoBERT phải cắt 67,4 % số tin train và mất 21,6 % số token; với giới hạn 512 token, CafeBERT vẫn phải cắt 18,7 % số tin (Bảng 3.5).

Phân bố mức lương lệch phải: hệ số lệch của lương thô là 12,15, với một đuôi dài các tin lương rất cao; 99 % số tin trả không quá 50 triệu nhưng tin cao nhất ghi 500 triệu (mục 3.3.2).

Thông tin đầu vào khác nhau giữa các bộ dữ liệu: mô hình đọc 11 cột của VietJobs, trong khi bộ dữ liệu ngoài VietJobs-37K chỉ có ba cột tiêu đề, mô tả và yêu cầu (mục 4.9). Mô hình học trên đầu vào đầy đủ vì vậy phải được đánh giá trên một bộ thiếu tám trường phụ.

## 1.6. Mục tiêu của đề tài

Mục tiêu tổng quát: xây dựng mô hình học sâu phân loại ngành nghề và ước lượng mức lương từ nội dung tin tuyển dụng tiếng Việt.

Mục tiêu cụ thể: (1) biểu diễn tin tuyển dụng bằng vectơ ngữ cảnh từ các mô hình ngôn ngữ tiền huấn luyện; (2) so sánh năm bộ mã hóa PhoBERT, CafeBERT, XLM-R, ViSoBERT và BamiBERT trên cùng một cấu hình; (3) so sánh đầu Dense và đầu RNN trên cùng vectơ biểu diễn; (4) so sánh học đơn nhiệm và học đa nhiệm cho hai bài toán, rồi chọn cấu hình tốt nhất trên tập dev; (5) đối chiếu với mốc không dùng mô hình và với dò tuyến tính trên cùng vectơ; (6) đánh giá mô hình chốt trên tập test và khả năng tổng quát hóa trên bộ dữ liệu ngoài VietJobs-37K.

## 1.7. Đối tượng và phạm vi nghiên cứu

Đối tượng nghiên cứu là nội dung văn bản của tin tuyển dụng tiếng Việt và mối liên hệ giữa nội dung đó với ngành nghề và mức lương của vị trí.

Phạm vi dữ liệu: bộ VietJobs gồm 48.092 tin thô, còn 47.707 tin sau khi loại trùng khớp hoàn toàn, thuộc 16 nhóm ngành. Đề tài loại 5.220 tin trùng toàn bộ 17 cột nhưng khác nhãn ngành, rồi chỉ giữ tin có công bố lương, còn 30.279 tin. Số tin này được chia train:test = 8:2, rồi train:dev = 9:1, được 21.801 / 2.422 / 6.056 tin. Cả hai bài toán dùng chung một bộ chia. Đơn vị lương là triệu đồng mỗi tháng.

Phạm vi mô hình: các bộ mã hóa được giữ đóng băng trọng số; chỉ phần đầu mạng phía sau được huấn luyện. Đề tài không tinh chỉnh bộ mã hóa.

## 1.8. Phương pháp nghiên cứu

Đề tài đi theo quy trình thực nghiệm hai giai đoạn trên cùng một bộ siêu tham số chung. Giai đoạn 1 dựng đầu Dense trên vectơ gộp của năm bộ mã hóa, mỗi cấu hình chạy 5 lần; giai đoạn này cũng so hai cách xử lý tin dài: cắt bỏ phần vượt giới hạn, và cắt thành đoạn rồi gộp. Giai đoạn 2 thay đầu Dense bằng đầu RNN đọc chuỗi token (hai nhánh BiGRU và BiLSTM song song, mỗi nhánh có một lớp tích chập), và gộp hai bài toán vào một mô hình đa nhiệm. Đề tài cũng thử nhãn mềm để xử lý nhãn nhiễu trên đầu Dense.

Mọi lựa chọn mô hình và siêu tham số đều dựa trên tập dev. Tập test không dùng để chọn mô hình. Mỗi kết quả được so với mốc không dùng mô hình và với dò tuyến tính trên cùng vectơ biểu diễn.

## 1.9. Những đóng góp của đề tài

Một mô hình học đa nhiệm cho cả hai bài toán trên bộ dữ liệu VietJobs, gồm bộ mã hóa CafeBERT và phần thân RNN dùng chung. Trên tập dev, mô hình đạt macro-F1 0,6425 cho phân loại và MAE 3,48 triệu cho ước lượng lương. Trên tập test, hai con số này là 0,6262 và 3,85 triệu.

So sánh có hệ thống năm bộ mã hóa và hai kiến trúc đầu mạng trên cùng một cấu hình. Với đầu Dense, trung bình 5 lần chạy trên dev, CafeBERT đạt macro-F1 cao nhất (0,6296 ± 0,0023). Với đầu RNN, CafeBERT đạt 0,6406, BamiBERT 0,6402, PhoBERT 0,6330, XLM-R 0,6290 và ViSoBERT 0,6210. Ở cả năm bộ mã hóa, đầu RNN cao hơn đầu Dense 0,011–0,040 macro-F1 và giảm MAE 0,49–0,81 triệu.

Đánh giá hai cách xử lý tin dài vượt giới hạn của bộ mã hóa. Cắt đoạn thay cho cắt bỏ tăng macro-F1 của CafeBERT thêm 0,0064 và giảm MAE của PhoBERT 0,059 triệu, cả 5 lần chạy đều theo cùng chiều; với BamiBERT, bộ mã hóa gần như không phải cắt tin nào, hai cách cho kết quả gần như nhau (mục 4.4.4).

Đánh giá khả năng tổng quát hóa trên bộ dữ liệu ngoài VietJobs-37K. Mô hình chốt đạt macro-F1 0,6291 cho phân loại (2.814 tin) nhưng MAE lương tăng lên 5,99 triệu (6.114 tin). Khi bỏ tám trường phụ khỏi dev, MAE tăng từ 3,480 lên 5,046 triệu, cho thấy mức tăng này gắn với việc bộ ngoài chỉ có ba cột văn bản (mục 4.9).

Một giao thức thực nghiệm chống rò rỉ dữ liệu: số lương trong 11 cột đầu vào được che; các tin trùng nội dung nhưng khác nhãn được loại trước khi chia.

## 1.10. Cấu trúc khóa luận

Khóa luận gồm năm chương. Chương 1 – Tổng quan: bối cảnh, vấn đề, mô tả bài toán, các công trình liên quan, thách thức, mục tiêu, phạm vi, phương pháp và đóng góp. Chương 2 – Cơ sở lý thuyết: các mô hình ngôn ngữ tiền huấn luyện và cách xử lý tin dài, các kiến trúc đầu mạng và học đa nhiệm, hàm mất mát và cách làm mịn dữ liệu trước khi học, và cách đánh giá, chẩn đoán mô hình. Chương 3 – Dữ liệu và hệ thống đề xuất: nguồn dữ liệu, tiền xử lý, phân tích khám phá và mô tả hệ thống. Chương 4 – Cài đặt thử nghiệm và kết quả: độ đo, thiết lập tham số, hai giai đoạn thử nghiệm, kết quả của mô hình chốt, phân tích lỗi và đánh giá ngoài. Chương 5 – Kết luận và hướng phát triển.
