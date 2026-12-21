[← Chương 1](02-chuong-1-gioi-thieu.md) · [Bảng điều khiển](00-index.md) · [Chương 3 →](04-chuong-3-phuong-phap.md)

# CHƯƠNG 2. CƠ SỞ LÝ THUYẾT

Bài toán của đề tài gồm hai việc: đọc một tin tuyển dụng rồi cho biết tin thuộc ngành nào, và ước lượng mức lương. Máy tính không đọc được chữ, nó chỉ tính được trên con số. Vì vậy chương này trả lời lần lượt bốn câu hỏi: biến một tin thành dãy số bằng cách nào (2.1), đọc dãy số đó để ra kết quả bằng cách nào (2.2), dạy mô hình học ra sao khi dữ liệu lệch và nhãn có nhiễu (2.3), và làm sao biết mô hình tốt hay dở, dở ở đâu (2.4).

## 2.1. Biểu diễn văn bản bằng mô hình ngôn ngữ tiền huấn luyện

Đề tài biến chữ thành số bằng mô hình ngôn ngữ tiền huấn luyện. Mô hình này được cho đọc một kho văn bản rất lớn và tập đoán lại những từ bị che đi. Để đoán đúng, nó phải học được nghĩa của từ trong ngữ cảnh. Sau khi học xong, mỗi token (một từ hoặc một mảnh từ) được nó biến thành một vectơ, tức một dãy vài trăm con số. Hai đoạn văn có nghĩa gần nhau sẽ cho vectơ gần nhau. BERT [2], xây trên kiến trúc Transformer [1], là mô hình tiêu biểu của cách làm này; PhoBERT và XLM-R đều được huấn luyện theo biến thể RoBERTa [3] của BERT.

Dùng lại hiểu biết đã học trên kho văn bản lớn cho một bài toán khác gọi là học chuyển giao (transfer learning). Đề tài dùng học chuyển giao theo cách đơn giản nhất: giữ nguyên bộ mã hóa, không huấn luyện lại. Mỗi tin được mã hóa một lần, vectơ được lưu vào đĩa, và chỉ phần đầu mạng phía sau được huấn luyện. Nhờ vậy đề tài so sánh được năm bộ mã hóa và nhiều đầu mạng mà không tốn nhiều máy. Với mô hình chốt, vectơ của mỗi token là trung bình bốn lớp ẩn cuối của CafeBERT.

### 2.1.1. PhoBERT

PhoBERT [4] là mô hình ngôn ngữ được huấn luyện riêng cho tiếng Việt. Đề tài dùng bản phobert-base-v2, cho vectơ 768 chiều. PhoBERT khác các bộ mã hóa còn lại ở hai điểm.

Thứ nhất, tiếng Việt viết cách nhau theo âm tiết chứ không theo từ: “nhân viên” là một từ nhưng gồm hai âm tiết. PhoBERT được học trên văn bản đã tách từ, trong đó “nhân viên” được viết liền thành nhân\_viên. Vì vậy văn bản phải được tách từ trước khi đưa vào; đề tài dùng thư viện underthesea [5]. Thứ hai, PhoBERT chỉ đọc được tối đa 256 token mỗi lần.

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

Mạng kết nối đầy đủ là loại mạng nơ-ron cơ bản nhất: vectơ đầu vào được nhân với ma trận trọng số, qua một hàm phi tuyến, rồi lặp lại vài lớp như vậy. Mỗi lớp gồm nhiều nơ-ron; mỗi nơ-ron tính ra một con số, nên số nơ-ron của một lớp là độ dài vectơ mà lớp đó trả ra. Trong đề tài, vectơ của cả tin được lấy bằng cách tính trung bình vectơ các token, rồi đi qua vài lớp kết nối đầy đủ tới lớp ra. Số lớp và tham số của đầu Dense được nêu ở mục 4.2.1.

Đầu Dense nhỏ và chạy nhanh. Điểm yếu nằm ở bước lấy trung bình: trung bình thì không còn thứ tự từ, nên “không yêu cầu kinh nghiệm” và “yêu cầu kinh nghiệm” có thể cho vectơ khá giống nhau.

### 2.2.2. BiGRU, BiLSTM và CNN

Mạng hồi quy (RNN) khắc phục điểm yếu trên bằng cách đọc chuỗi lần lượt từ đầu đến cuối, vừa đọc vừa cập nhật một “trí nhớ” tóm tắt phần đã đọc. Trí nhớ này là một vectơ, gọi là trạng thái ẩn; độ dài của vectơ này gọi là kích thước ẩn (hidden size). LSTM và GRU là hai loại RNN có thêm các cổng quyết định nên nhớ gì, quên gì, giúp giữ được thông tin qua chuỗi dài. Bản hai chiều (BiLSTM, BiGRU) đọc thêm một lượt từ cuối về đầu, để mỗi vị trí biết cả phần trước lẫn phần sau nó. Sau đó, một lớp tích chập một chiều (CNN) quét trên chuỗi kết quả để bắt các cụm từ ngắn có ý nghĩa.

Đầu RNN của đề tài theo kiến trúc của Tran, Vo và Luu [14]. Chuỗi vectơ token đi song song qua hai nhánh, một nhánh BiGRU và một nhánh BiLSTM. Mỗi nhánh có một lớp tích chập với hàm kích hoạt GELU, rồi được tóm lại bằng hai phép gộp: lấy trung bình và lấy giá trị lớn nhất, bỏ qua phần đệm. Kết quả hai nhánh được ghép lại, chuẩn hóa, rồi đưa qua hai lớp kết nối đầy đủ để ra kết quả.

### 2.2.3. Học đa nhiệm

Ngành nghề và mức lương đều được suy ra từ cùng một tin. Học đa nhiệm [7] tận dụng điều đó: thay vì huấn luyện hai mô hình riêng, đề tài huấn luyện một mô hình có phần thân dùng chung và hai đầu ra. Khi phần thân phải phục vụ cả hai bài toán, nó buộc phải học cách biểu diễn tổng quát hơn; nhờ vậy mỗi bài toán ít học thuộc tập huấn luyện hơn.

Trong đề tài, phần thân (Dense hoặc RNN) tách thành một đầu phân loại 16 ngành và một đầu ước lượng lương. Với thân RNN, phần dùng chung dừng ở bước ghép hai nhánh; mỗi đầu ra có lớp chuẩn hóa và hai lớp kết nối đầy đủ riêng. Với thân Dense, phần dùng chung gồm lớp chuẩn hóa và lớp ẩn 256 nơ-ron; mỗi đầu ra có lớp 128 nơ-ron riêng. Mô hình chốt của đề tài là mô hình đa nhiệm có phần thân RNN, đọc vectơ của CafeBERT. Mô hình học bằng cách giảm tổng hai sai số:

*L = CE(ngành) + α · SmoothL1(lương), α = 5        (2.1)*

CE là sai số phân loại, SmoothL1 là sai số ước lượng lương (cả hai được giải thích ở mục 2.3). Hệ số α cân bằng độ lớn giữa hai phần. Trong sai số lương, mỗi tin được nhân với một trọng số theo khoảng lương của nó (mục 2.3.2).

## 2.3. Hàm mất mát và cách làm mịn dữ liệu trước khi học

Hàm mất mát là con số đo mô hình đoán sai nhiều hay ít. Mô hình học bằng cách làm con số này nhỏ dần. Mô hình của đề tài có hai đầu ra, nên dùng hai hàm mất mát: Cross-Entropy cho ngành và SmoothL1 cho lương. Dữ liệu lại lệch ở cả hai phía, nên mỗi hàm đi kèm một bộ trọng số. Bảng 2.1 tóm tắt.

**Bảng 2.1: Hàm mất mát và trọng số đi kèm**

| Đầu ra | Vấn đề của dữ liệu | Hàm mất mát | Trọng số và xử lý đi kèm |
| :---- | :---- | :---- | :---- |
| Ngành | Ngành lớn nhất nhiều tin gấp 28,9 lần ngành nhỏ nhất (mục 3.3.1) | Cross-Entropy | Trọng số lớp theo số mẫu hiệu dụng; làm mịn nhãn 0,05 |
| Lương | Lương lệch phải, vài tin lương rất cao | SmoothL1, ngưỡng 0,1 | Đổi lương sang thang logarit; trọng số theo bảy khoảng lương |

### 2.3.1. Phân loại ngành: Cross-Entropy và trọng số lớp

Mô hình đoán xác suất cho từng ngành. Nếu p là xác suất nó dành cho ngành đúng, mức phạt là:

![Công thức (2.2)](cong-thuc-2-3-binh-dan/cong-thuc-2-2-cross-entropy.png)        (2.2)

Đoán đúng chắc chắn (p gần 1) thì gần như không bị phạt; đoán ngành đúng chỉ 10 % thì bị phạt
gấp 21,9 lần so với 90 %.

Trọng số lớp. Ngành kinh doanh có 3.606 tin train, ngành nông nghiệp chỉ 118 tin. Để mô hình
không bỏ quên ngành ít tin, mỗi tin được nhân thêm trọng số w của ngành nó: ngành càng ít tin,
w càng lớn (n là số tin của ngành):

![Công thức (2.3)](cong-thuc-2-3-binh-dan/cong-thuc-2-3-trong-so-lop.png)        (2.3)

Kết quả: một tin nông nghiệp nặng 6,405 còn một tin kinh doanh chỉ 0,733.

Làm mịn nhãn. Nhãn ngành không hoàn toàn đúng: chính người mã hóa nghề chuyên nghiệp chỉ đồng
ý với nhau khoảng 51 % [20], và nhãn VietJobs được gán không nhất quán [13]. Vì vậy mô hình được
dạy tin 95,3 % vào ngành ghi trên tin, phần còn lại chia đều cho các ngành:

![Công thức (2.4)](cong-thuc-2-3-binh-dan/cong-thuc-2-4-lam-min-nhan.png)        (2.4)

### 2.3.2. Dự đoán lương: SmoothL1 và trọng số theo khoảng lương

Vài tin có lương rất cao làm phân bố lương lệch hẳn về một phía (mục 3.3.2). Vì vậy lương được đổi
sang thang logarit, để "gấp đôi" luôn cách nhau như nhau, dù là 10 lên 20 triệu hay 50 lên 100 triệu:

![Công thức (2.5)](cong-thuc-2-3-binh-dan/cong-thuc-2-5-logarit.png)        (2.5)

Sai lệch d giữa lương đoán và lương thật được phạt bằng SmoothL1, một dạng hàm Huber [8]:

![Công thức (2.6)](cong-thuc-2-3-binh-dan/cong-thuc-2-6-smoothl1.png)        (2.6)

Sai ít thì phạt theo bình phương, để mô hình chỉnh kỹ gần đáp án. Sai nhiều thì phạt tăng đều, để
vài tin lệch xa không kéo cả mô hình theo.

Trọng số theo khoảng lương. Lương được chia bảy khoảng (mốc 6; 10; 15; 20; 30 và 50 triệu), và
khoảng ít tin được nhân trọng số lớn hơn theo cùng công thức (2.3) (Bảng 4.2). Phần phạt ngành và
phần phạt lương được cộng lại theo (2.1).

## 2.4. Đánh giá và chẩn đoán mô hình

### 2.4.1. Mốc so sánh: mô hình đối chứng

Mốc so sánh trả lời câu hỏi “mô hình có hơn cách đoán mò không?”. Đề tài dùng hai mức. Mức thứ nhất không cần mô hình: luôn đoán ngành đông nhất, hoặc luôn đoán mức lương trung vị của tập huấn luyện. Mức thứ hai là dò tuyến tính: một bộ phân loại hoặc hồi quy tuyến tính đặt trên cùng vectơ CafeBERT. Mô hình chốt phải vượt cả hai mới đáng kể.

### 2.4.2. Sai số huấn luyện và khả năng tổng quát hóa

Khi mô hình còn sai, cần biết nó sai vì học chưa đủ hay vì học thuộc tập huấn luyện. Hai trường hợp này cần cách sửa ngược nhau, và được nhận ra bằng cách so sai số trên hai tập.

Sai số huấn luyện là sai số trên chính các tin mô hình đã học (tập train). Sai số kiểm định là sai số trên tập dev, gồm các tin mô hình chưa thấy khi học. So hai sai số này là cách chẩn đoán thông dụng khi mô hình còn sai [24]. Khoảng cách giữa chúng gọi là khoảng cách tổng quát hóa (generalization gap). Với accuracy và macro-F1, độ đo càng cao càng tốt, khoảng cách là điểm trên train trừ điểm trên dev; với MAE, độ đo càng thấp càng tốt, khoảng cách là MAE trên dev trừ MAE trên train:

Gap_Acc = Accuracy_train − Accuracy_dev        (2.7)

Gap_F1 = MacroF1_train − MacroF1_dev        (2.8)

Gap_MAE = MAE_dev − MAE_train        (2.9)

Chưa khớp (underfitting) là khi sai số huấn luyện còn cao: mô hình chưa học được bài ngay trên dữ liệu nó đã thấy. Quá khớp (overfitting) là khi sai số huấn luyện thấp nhưng khoảng cách tổng quát hóa lớn: mô hình học thuộc cả những chi tiết riêng của tập huấn luyện. Chưa khớp cần mô hình mạnh hơn hoặc học lâu hơn; quá khớp cần các biện pháp chống học thuộc như dropout, suy giảm trọng số (weight decay: phạt các trọng số lớn), hoặc dừng sớm khi kết quả trên tập dev không còn tăng.

Đường học (learning curve) cho thấy quá trình này theo thời gian: kết quả trên train và trên dev được ghi sau mỗi epoch. Khi mất mát trên train vẫn giảm mà kết quả trên dev bắt đầu xấu đi, mô hình đã bắt đầu quá khớp, và epoch có kết quả tốt nhất trên dev là điểm nên giữ lại. Độ dao động khi chạy lại cùng một cấu hình với hạt giống ngẫu nhiên khác là một đại lượng riêng: nó đo độ ổn định của kết quả, không phải khoảng cách tổng quát hóa.

### 2.4.3. Phân tích lỗi, nhãn sai và lệch dữ liệu

Phân tích lỗi nghĩa là mở các tin mô hình đoán sai ra đọc, thay vì chỉ nhìn con số tổng. Công cụ chính là ma trận nhầm lẫn, cho biết ngành nào hay bị nhầm sang ngành nào, cùng F1 của từng ngành đặt cạnh số tin của ngành đó, để xem các ngành ít tin có bị đoán kém hơn không (lệch lớp).

Khi đọc lỗi, cần phân biệt mô hình sai với nhãn sai. Nếu một kiểu tin thường bị gán lúc vào ngành này, lúc vào ngành kia, thì mô hình sẽ “nhầm” đúng ở chỗ đó, và chính con số đánh giá cũng bị kéo xuống. Đề tài không sửa nhãn, để mọi cải thiện đến từ mô hình chứ không từ việc sửa dữ liệu. Các nhóm tin xung đột nhãn chỉ bị bỏ ở bước làm sạch (mục 3.2.1). Vì đề tài không có đánh giá nhãn độc lập, một lỗi rơi vào cặp ngành có nhãn nhiễu chỉ cho thấy lỗi và nhãn nhiễu đi cùng nhau, không chứng minh lỗi đó do nhãn sai.

Lệch dữ liệu xảy ra khi tập huấn luyện và tập đánh giá không giống nhau về phân phối. Khi đó, kết quả trên dev thấp hơn trên train chưa chắc do học thuộc, mà có thể do hai tập vốn khác nhau. Đề tài so tỷ lệ các ngành giữa các tập, và chấm thêm trên một bộ dữ liệu bên ngoài, VietJobs-37K, để xem mô hình có giữ được kết quả trên dữ liệu không dùng khi huấn luyện (mục 3.2.3 và 4.9).

### 2.4.4. Chiến lược cải thiện trực giao

Khi sửa mô hình, mỗi lần chỉ nên đổi một thứ. Nếu cùng lúc đổi bộ mã hóa và đổi hàm mất mát mà kết quả tăng thì không biết được thay đổi nào có tác dụng. Nguyên tắc này gọi là trực giao hóa: mỗi thay đổi nhắm vào đúng một vấn đề đã chẩn đoán, như chưa khớp hay quá khớp ở mục 2.4.2, và trong mỗi lần thử, dữ liệu, cách chia tập và các siêu tham số khác được giữ nguyên. Tập test không được dùng để chọn mô hình hay siêu tham số; mọi lựa chọn đều dựa trên tập dev.
