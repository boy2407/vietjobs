[← Chương 1](02-chuong-1-gioi-thieu.md) · [Bảng điều khiển](00-index.md) · [Chương 3 →](04-chuong-3-phuong-phap.md)

# CHƯƠNG 2. CƠ SỞ LÝ THUYẾT

Bài toán của đề tài gồm hai việc: đọc một tin tuyển dụng rồi cho biết tin thuộc ngành nào, và ước lượng mức lương. Máy tính không đọc được chữ, nó chỉ tính được trên con số. Vì vậy chương này trả lời lần lượt bốn câu hỏi: biến một tin thành dãy số bằng cách nào (2.1), đọc dãy số đó để ra kết quả bằng cách nào (2.2), dạy mô hình học ra sao khi dữ liệu lệch và nhãn có nhiễu (2.3), và làm sao biết mô hình tốt hay dở, dở ở đâu (2.4).

## 2.1. Biểu diễn văn bản bằng mô hình ngôn ngữ tiền huấn luyện

Đề tài biến chữ thành số bằng mô hình ngôn ngữ tiền huấn luyện. Mô hình này được cho đọc một kho văn bản rất lớn và tập đoán lại những từ bị che đi. Để đoán đúng, nó phải học được nghĩa của từ trong ngữ cảnh. Sau khi học xong, mỗi token (một từ hoặc một mảnh từ) được nó biến thành một vectơ, tức một dãy vài trăm con số. Hai đoạn văn có nghĩa gần nhau sẽ cho vectơ gần nhau. BERT [2], xây trên kiến trúc Transformer [1], là mô hình tiêu biểu của cách làm này; PhoBERT và XLM-R đều được huấn luyện theo biến thể RoBERTa [3] của BERT.

Dùng lại hiểu biết đã học trên kho văn bản lớn cho một bài toán khác gọi là học chuyển giao (transfer learning). Đề tài dùng học chuyển giao theo cách đơn giản nhất: giữ nguyên bộ mã hóa, không huấn luyện lại. Mỗi tin được mã hóa một lần, vectơ được lưu vào đĩa, và chỉ phần đầu mạng phía sau được huấn luyện. Nhờ vậy đề tài so sánh được năm bộ mã hóa và nhiều đầu mạng mà không tốn nhiều máy. Mô hình chốt lấy vectơ là trung bình của bốn lớp cuối của CafeBERT.

### 2.1.1. PhoBERT

PhoBERT [4] là mô hình ngôn ngữ được huấn luyện riêng cho tiếng Việt. Đề tài dùng bản phobert-base-v2, cho vectơ 768 chiều. Có hai điều cần lưu ý khi đưa dữ liệu vào.

Thứ nhất, tiếng Việt viết cách nhau theo âm tiết chứ không theo từ: “nhân viên” là một từ nhưng gồm hai âm tiết. PhoBERT được học trên văn bản đã tách từ, trong đó “nhân viên” được viết liền thành nhân\_viên. Vì vậy văn bản phải được tách từ trước khi đưa vào; đề tài dùng thư viện underthesea [5]. Nếu quên bước này, chương trình vẫn chạy bình thường, không báo lỗi, nhưng vectơ sẽ kém đi. Thứ hai, PhoBERT chỉ đọc được tối đa 256 token mỗi lần.

### 2.1.2. CafeBERT

CafeBERT là mô hình cho tiếng Việt, được xây dựng tiếp từ XLM-R [17] bản lớn và giới thiệu cùng bộ đánh giá VLUE [15]. Vectơ của nó có 1.024 chiều. So với PhoBERT, CafeBERT tiện hơn ở hai điểm. Nó đọc thẳng văn bản chưa tách từ, vì bộ tách token của nó tự xử lý âm tiết. Và nó đọc được tới 512 token, gấp đôi PhoBERT. Tin tuyển dụng sau khi ghép các trường thường dài, nên giới hạn dài hơn giúp ít tin bị cắt hơn (mục 3.3.5). CafeBERT là bộ mã hóa của mô hình chốt; Chương 4 trình bày các phép so sánh dẫn tới lựa chọn này.

### 2.1.3. Các bộ mã hóa đối chiếu: ViSoBERT, XLM-R, BamiBERT

Để biết lựa chọn bộ mã hóa có đúng không, đề tài so sánh thêm ba mô hình, cả ba đều đọc văn bản chưa tách từ. ViSoBERT [16] học trên văn bản mạng xã hội tiếng Việt và đọc tối đa 512 token. XLM-R [17] bản cơ sở là mô hình đa ngữ, cùng họ với CafeBERT nhưng nhỏ hơn (768 chiều), đọc tối đa 512 token. BamiBERT [18] là mô hình cho tiếng Việt, đọc tối đa 1.024 token.

### 2.1.4. Xử lý tin dài: cắt bỏ và cắt đoạn

Mỗi bộ mã hóa chỉ đọc được một số token nhất định. Tin dài hơn thì phải xử lý theo một trong hai cách.

Cách thứ nhất là cắt bỏ: giữ phần đầu tin vừa đủ giới hạn, bỏ phần còn lại. Cách này đơn giản, nhưng thông tin ở cuối tin mất hẳn. Ngoài ra, bộ mã hóa nào có giới hạn ngắn hơn thì đọc ít chữ hơn, nên so sánh các bộ mã hóa với nhau không còn công bằng.

Cách thứ hai là cắt đoạn: chia tin thành nhiều đoạn liên tiếp, mỗi đoạn vừa giới hạn, cho bộ mã hóa đọc từng đoạn rồi ghép kết quả lại. Với đầu Dense, vectơ của tin là trung bình vectơ của mọi token trong mọi đoạn. Với đầu RNN, các đoạn được nối lại đúng thứ tự thành một chuỗi dài. Tin ngắn, vừa một đoạn, cho kết quả y hệt cách cắt bỏ. Cái giá phải trả là mỗi đoạn được đọc riêng, nên đầu đoạn sau không biết đoạn trước nói gì.

Đề tài dùng cắt đoạn để mọi bộ mã hóa đều đọc trọn tin. Lợi ích đo được của việc này được trình bày ở mục 4.4.4.

## 2.2. Các kiến trúc đầu mạng

Bộ mã hóa chỉ cho ra vectơ; nó chưa nói tin thuộc ngành nào hay lương bao nhiêu. Phần làm việc đó gọi là đầu mạng. Đề tài dùng hai loại. Đầu Dense đọc một vectơ duy nhất đại diện cho cả tin. Đầu RNN đọc cả chuỗi vectơ, từng token một, theo đúng thứ tự trong tin.

### 2.2.1. Mạng kết nối đầy đủ (Dense)

Mạng kết nối đầy đủ là loại mạng nơ-ron cơ bản nhất: vectơ đầu vào được nhân với ma trận trọng số, qua một hàm phi tuyến, rồi lặp lại vài lớp như vậy. Mỗi lớp gồm nhiều nơ-ron; mỗi nơ-ron tính ra một con số, nên số nơ-ron của một lớp là độ dài vectơ mà lớp đó trả ra. Trong đề tài, vectơ của cả tin được lấy bằng cách tính trung bình vectơ các token. Vectơ này được chuẩn hóa (LayerNorm), rồi đi qua hai lớp ẩn 256 và 128 nơ-ron, mỗi lớp dùng hàm kích hoạt GELU và dropout 0,3. Lớp cuối có 16 nơ-ron cho bài phân loại, hoặc 1 nơ-ron cho bài lương.

Đầu Dense nhỏ và chạy nhanh. Điểm yếu nằm ở bước lấy trung bình: trung bình thì không còn thứ tự từ, nên “không yêu cầu kinh nghiệm” và “yêu cầu kinh nghiệm” có thể cho vectơ khá giống nhau.

### 2.2.2. BiGRU, BiLSTM và CNN

Mạng hồi quy (RNN) khắc phục điểm yếu trên bằng cách đọc chuỗi lần lượt từ đầu đến cuối, vừa đọc vừa cập nhật một “trí nhớ” tóm tắt phần đã đọc. Trí nhớ này là một vectơ, gọi là trạng thái ẩn; độ dài của vectơ này gọi là kích thước ẩn (hidden size). LSTM và GRU là hai loại RNN có thêm các cổng quyết định nên nhớ gì, quên gì, giúp giữ được thông tin qua chuỗi dài. Bản hai chiều (BiLSTM, BiGRU) đọc thêm một lượt từ cuối về đầu, để mỗi vị trí biết cả phần trước lẫn phần sau nó. Sau đó, một lớp tích chập một chiều (CNN) quét trên chuỗi kết quả để bắt các cụm từ ngắn có ý nghĩa.

Đầu RNN của đề tài theo kiến trúc của Tran, Vo và Luu [14]. Chuỗi vectơ token đi song song qua hai nhánh, một nhánh BiGRU và một nhánh BiLSTM. Mỗi nhánh có một lớp tích chập với hàm kích hoạt GELU, rồi được tóm lại bằng hai phép gộp: lấy trung bình và lấy giá trị lớn nhất, bỏ qua phần đệm. Kết quả hai nhánh được ghép lại, chuẩn hóa, rồi đưa qua hai lớp kết nối đầy đủ để ra kết quả.

### 2.2.3. Học đa nhiệm

Ngành nghề và mức lương đều được suy ra từ cùng một tin. Học đa nhiệm [7] tận dụng điều đó: thay vì huấn luyện hai mô hình riêng, đề tài huấn luyện một mô hình có phần thân dùng chung và hai đầu ra. Khi phần thân phải phục vụ cả hai việc, nó buộc phải học cách biểu diễn tổng quát hơn, và việc này giúp hạn chế việc học thuộc lòng của việc kia.

Trong đề tài, phần thân (Dense hoặc RNN) tách thành một đầu phân loại 16 ngành và một đầu ước lượng lương. Với thân RNN, phần dùng chung dừng ở bước ghép hai nhánh; mỗi đầu ra có lớp chuẩn hóa và hai lớp kết nối đầy đủ riêng. Với thân Dense, phần dùng chung gồm lớp chuẩn hóa và lớp ẩn 256 nơ-ron; mỗi đầu ra có lớp 128 nơ-ron riêng. Mô hình chốt của đề tài là mô hình đa nhiệm có phần thân RNN, đọc vectơ của CafeBERT. Mô hình học bằng cách giảm tổng hai sai số:

*L = CE(ngành) + α · SmoothL1(lương), α = 5        (2.1)*

CE là sai số phân loại, SmoothL1 là sai số ước lượng lương (cả hai được giải thích ở mục 2.3). Hệ số α cân bằng độ lớn giữa hai phần. Trong sai số lương, mỗi tin được nhân với một trọng số theo khoảng lương của nó, để khoảng lương ít tin không bị bỏ quên. Lương được chia thành bảy khoảng: dưới 6, 6–10, 10–15, 15–20, 20–30, 30–50 và trên 50 triệu đồng. Trọng số của mỗi khoảng tính theo cùng công thức với trọng số lớp ở mục 2.3, rồi được chuẩn hóa để trung bình bằng 1.

## 2.3. Hàm mất mát và cách làm mượt dữ liệu trước khi học

Hàm mất mát là con số đo mô hình đoán sai nhiều hay ít. Mô hình học bằng cách làm con số này nhỏ dần. Mô hình của đề tài có hai đầu ra, nên dùng hai hàm mất mát: Cross-Entropy cho ngành và SmoothL1 cho lương. Dữ liệu lại lệch ở cả hai phía, nên mỗi hàm đi kèm một bộ trọng số. Bảng 2.1 tóm tắt.

**Bảng 2.1: Hàm mất mát và trọng số đi kèm**

| Đầu ra | Vấn đề của dữ liệu | Hàm mất mát | Trọng số và xử lý đi kèm |
| :---- | :---- | :---- | :---- |
| Ngành | Số tin giữa các ngành chênh lệch 30,6 lần | Cross-Entropy | Trọng số lớp theo số mẫu hiệu dụng; làm mịn nhãn 0,05 |
| Lương | Lương lệch phải, vài tin lương rất cao | SmoothL1, ngưỡng 0,1 | Đổi lương sang thang logarit; trọng số theo bảy khoảng lương |

### 2.3.1. Phân loại ngành: Cross-Entropy và trọng số lớp

Với mỗi tin, mô hình chia xác suất cho 16 ngành. Cross-Entropy phạt theo xác suất mô hình dành cho ngành ghi trên tin: xác suất càng thấp thì phạt càng nặng, và nặng lên rất nhanh. Nếu mô hình chỉ tin 10 % vào ngành đúng, mức phạt là 2,303. Mức này gấp 21,9 lần so với khi tin 90 %.

Vấn đề. Trong 21.801 tin huấn luyện, ngành kinh doanh có 3.606 tin, còn ngành nông nghiệp chỉ có 118 tin, ít hơn 30,6 lần. Khi mỗi tin được tính như nhau, ngành đông tin chiếm phần lớn tổng lỗi, nên mô hình nghiêng về các ngành đông.

Đề tài nhân mức phạt của mỗi tin với trọng số của ngành chứa tin đó. Ngành càng ít tin thì trọng số càng lớn. Trọng số không tính thẳng theo số tin mà theo số mẫu hiệu dụng: các tin cùng ngành lặp lại thông tin của nhau, giống hỏi 100 người cùng một nhóm thì nhiều câu trả lời trùng nhau, nên thêm tin thì thông tin mới tăng chậm dần. Khi hệ số bằng 0,999 thì 118 tin nông nghiệp có giá trị như 111,4 tin, còn 3.606 tin kinh doanh chỉ như 972,9 tin. Một tin nông nghiệp nhận trọng số 6,405. Một tin kinh doanh nhận 0,733. Chênh lệch ảnh hưởng giữa hai ngành giảm từ 30,6 lần xuống 3,5 lần. Các trọng số được chia cho mức trung bình để tổng mức phạt giữ nguyên độ lớn.

Ngành nghề chồng lấn nhau: người mã hóa nghề chuyên nghiệp cũng chỉ đồng ý với nhau khoảng 51 % ở mức chi tiết [20], và nhãn gốc của VietJobs được gán không nhất quán [13]. Vì vậy đề tài không dạy mô hình chắc chắn 100 % vào ngành ghi trên tin. Ngành đó giữ 95,3125 % xác suất. Phần còn lại chia đều cho mọi ngành. Mô hình vẫn ưu tiên ngành ghi trên tin, nhưng không bị phạt nặng khi dành một ít xác suất cho ngành gần nghĩa. Đề tài còn thử nhãn mềm cho nhãn không chắc chắn; cách này không được dùng, kết quả ở mục 4.6. Riêng với nhãn mềm, Cross-Entropy là một quy tắc chấm điểm chuẩn [21]: lỗi trung bình nhỏ nhất khi mô hình đoán đúng tỷ lệ thật. Vì vậy, khi dữ liệu đã có các bản lặp của cùng một tin, nhãn một ngành cũng dẫn mô hình tới tỷ lệ ngành của nhóm; các nghiên cứu trước cũng thấy độ chính xác chỉ tăng ít [22], [23].

### 2.3.2. Dự đoán lương: SmoothL1 và trọng số theo khoảng lương

Phần lớn tin có mức lương vừa phải, còn số ít tin có lương rất cao kéo dài phân bố về bên phải. Trên dữ liệu đã làm sạch, độ lệch của lương là 12,15. Độ lệch bằng 0 nghĩa là phân bố cân đối hai bên.

Trước khi học, lương được đổi sang thang logarit. Thang này so lương theo "gấp mấy lần" thay vì "hơn bao nhiêu tiền": từ 10 lên 20 triệu và từ 50 lên 100 triệu đều là gấp đôi, nên trên thang mới hai khoảng này gần bằng nhau (0,65 và 0,68). Độ lệch của lương giảm từ 12,15 xuống 0,04. Khi báo kết quả, dự đoán được đổi ngược về triệu đồng.

SmoothL1 đo khoảng cách giữa lương đoán và lương thật trên thang logarit. Đây là một dạng của hàm mất mát Huber [8]. Khi sai lệch nhỏ hơn ngưỡng 0,1 thì mức phạt tăng theo bình phương, nên mô hình được tinh chỉnh kỹ ở gần đáp án. Khi sai lệch vượt ngưỡng, mức phạt chỉ tăng đều theo độ lớn sai lệch, nên vài tin bị đoán lệch rất xa không chi phối việc học. Khi sai lệch tăng từ 0,5 lên 2 thì phạt bình phương tăng 16 lần, còn SmoothL1 chỉ tăng 4,3 lần.

Trọng số theo khoảng lương. Số tin cũng chênh lệch giữa các mức lương. Đề tài chia lương thành bảy khoảng theo các mốc 6; 10; 15; 20; 30 và 50 triệu đồng, rồi tính trọng số mỗi khoảng theo cùng cách với trọng số ngành ở mục 2.3.1. Khoảng từ 50 triệu trở lên ít tin nhất (269 tin) nhận trọng số 3,810. Khoảng 10 đến dưới 15 triệu nhiều tin nhất (8.684 tin) nhận 0,899. Với cùng một sai lệch, tin lương cao được tính nặng gấp 4,24 lần.

Phần mất mát ngành và phần mất mát lương được cộng lại theo công thức (2.1) ở mục 2.2.3.

## 2.4. Đánh giá và chẩn đoán mô hình

### 2.4.1. Mốc so sánh: mô hình đối chứng

Mốc so sánh trả lời câu hỏi “mô hình có hơn cách đoán mò không?”. Đề tài dùng hai mức. Mức thứ nhất không cần mô hình: luôn đoán ngành đông nhất, hoặc luôn đoán mức lương trung vị của tập huấn luyện. Mức thứ hai là đầu Dense đơn giản trên cùng vectơ. Mô hình đề xuất phải vượt cả hai mới đáng kể.

### 2.4.2. Độ lệch và phương sai

Khi mô hình còn sai, cần biết nó sai vì học chưa đủ hay vì học thuộc lòng. Hai trường hợp này cần cách sửa ngược nhau.

Độ lệch (bias) là phần sai còn lại ngay trên tập huấn luyện, tức trên chính những tin mô hình đã được học. Độ lệch cao nghĩa là mô hình chưa học được bài: thiếu khớp. Phương sai (variance) là phần sai tăng thêm khi chuyển sang tin chưa thấy. Phương sai cao nghĩa là mô hình học thuộc cả những chi tiết vụn vặt của tập huấn luyện: quá khớp.

Nếu độ lệch lớn, cần mô hình mạnh hơn hoặc học lâu hơn. Nếu phương sai lớn, cần các biện pháp chống học thuộc như dropout, weight decay, hoặc dừng sớm khi kết quả trên tập dev không còn tăng. Đề tài đo hai dấu hiệu của phương sai: kết quả dao động bao nhiêu khi chạy lại nhiều lần, và kết quả trên dev giảm bao nhiêu từ epoch tốt nhất tới epoch cuối.

### 2.4.3. Phân tích lỗi, nhãn sai và lệch dữ liệu

Phân tích lỗi nghĩa là mở các tin mô hình đoán sai ra đọc, thay vì chỉ nhìn con số tổng. Công cụ chính là ma trận nhầm lẫn, cho biết ngành nào hay bị nhầm sang ngành nào, cùng F1 của từng ngành đặt cạnh số tin của ngành đó.

Khi đọc lỗi, cần phân biệt mô hình sai với nhãn sai. Nếu một kiểu tin thường bị gán lúc vào ngành này, lúc vào ngành kia, thì mô hình sẽ “nhầm” đúng ở chỗ đó, và chính con số đánh giá cũng bị kéo xuống. Đề tài giữ nguyên nhãn và chỉ đo mức nhiễu, để mọi cải thiện đến từ mô hình chứ không từ việc sửa dữ liệu (mức nhiễu đo ở mục 3.2).

Lệch dữ liệu xảy ra khi tập huấn luyện và tập đánh giá không giống nhau về phân phối. Khi đó, kết quả trên dev thấp hơn trên train chưa chắc do học thuộc, mà có thể do hai tập vốn khác nhau. Đề tài so tỷ lệ các ngành giữa các tập, và chấm thêm trên một bộ dữ liệu bên ngoài, VietJobs-37K, để xem mô hình có giữ được kết quả trên dữ liệu không dùng khi huấn luyện (mục 3.2.3 và 4.9).

### 2.4.4. Chiến lược cải thiện trực giao

Khi sửa mô hình, mỗi lần chỉ nên đổi một thứ. Nếu cùng lúc đổi bộ mã hóa và đổi hàm mất mát mà kết quả tăng thì không biết được thay đổi nào có tác dụng. Nguyên tắc này gọi là trực giao hóa: mỗi thay đổi nhắm vào đúng một phần lỗi đã chẩn đoán ở mục 2.4.2, và trong mỗi lần thử, dữ liệu, cách chia tập và các siêu tham số khác được giữ nguyên. Tập test không được dùng để chọn mô hình hay siêu tham số; mọi lựa chọn đều dựa trên tập dev.
