# Nháp Chương 2 — viết lại theo MỤC LỤC trong Google Doc (T29)

Bản nháp để dán vào Doc `18Dee72O…`. Chỉ ghi những gì đề tài đã chạy trên dữ liệu v3. Số liệu đo được
để ở Chương 3–4, chương này chỉ trỏ tới.

---

## 2. CƠ SỞ LÝ THUYẾT

Bài toán của đề tài gồm hai việc: đọc một tin tuyển dụng rồi cho biết tin thuộc ngành
nào, và ước lượng mức lương. Máy tính không đọc được chữ, nó chỉ tính được trên con số.
Vì vậy chương này trả lời lần lượt bốn câu hỏi: biến một tin thành dãy số bằng cách nào
(2.1), đọc dãy số đó để ra kết quả bằng cách nào (2.2), dạy mô hình học ra sao khi dữ
liệu lệch và nhãn có nhiễu (2.3, 2.4), và làm sao biết mô hình tốt hay dở, dở ở đâu (2.5).

### 2.1. Biểu diễn văn bản bằng mô hình ngôn ngữ tiền huấn luyện

Đề tài biến chữ thành số bằng mô hình ngôn ngữ tiền huấn luyện. Mô hình này được cho đọc một kho văn bản rất lớn và tập đoán
lại những từ bị che đi. Để đoán đúng, nó phải học được nghĩa của từ trong ngữ cảnh. Sau
khi học xong, mỗi token (một từ hoặc một mảnh từ) được nó biến thành một vectơ, tức một
dãy vài trăm con số. Hai đoạn văn có nghĩa gần nhau sẽ cho vectơ gần nhau. BERT [2], xây
trên kiến trúc Transformer [1], là mô hình tiêu biểu của cách làm này; PhoBERT và XLM-R
đều được huấn luyện theo biến thể RoBERTa [3] của BERT.

Dùng lại hiểu biết đã học trên kho văn bản lớn cho một bài toán khác gọi là học chuyển
giao (transfer learning). Đề tài dùng học chuyển giao theo cách đơn giản nhất: giữ nguyên
bộ mã hóa, không huấn luyện lại. Mỗi tin được mã hóa một lần, vectơ được lưu vào đĩa, và
chỉ phần đầu mạng phía sau được huấn luyện. Nhờ vậy đề tài so sánh được năm bộ mã hóa và
nhiều đầu mạng mà không tốn nhiều máy. Mô hình chốt lấy vectơ là trung bình của bốn lớp
cuối của CafeBERT.

#### 2.1.1. PhoBERT

PhoBERT [4] là mô hình ngôn ngữ được huấn luyện riêng cho tiếng Việt. Đề tài dùng bản
`phobert-base-v2`, cho vectơ 768 chiều. Có hai điều cần lưu ý khi đưa dữ liệu vào.

Thứ nhất, tiếng Việt viết cách nhau theo âm tiết chứ không theo từ: “nhân viên” là một
từ nhưng gồm hai âm tiết. PhoBERT được học trên văn bản đã tách từ, trong đó “nhân viên”
được viết liền thành `nhân_viên`. Vì vậy văn bản phải được tách từ trước khi đưa vào;
đề tài dùng thư viện underthesea [5]. Nếu quên bước này, chương trình vẫn chạy bình
thường, không báo lỗi, nhưng vectơ sẽ kém đi. Thứ hai, PhoBERT chỉ đọc được tối đa
256 token mỗi lần.

#### 2.1.2. CafeBERT

CafeBERT là mô hình cho tiếng Việt, được xây dựng tiếp từ XLM-R [17] bản lớn và giới
thiệu cùng bộ đánh giá VLUE [15]. Vectơ của nó có 1.024 chiều. So với PhoBERT, CafeBERT
tiện hơn ở hai điểm. Nó đọc thẳng văn bản chưa tách từ, vì bộ tách token của nó tự xử lý
âm tiết. Và nó đọc được tới 512 token, gấp đôi PhoBERT. Tin tuyển dụng sau khi ghép các trường thường dài, nên giới hạn dài hơn giúp ít tin bị cắt hơn (mục 3.3.4). CafeBERT là bộ mã hóa của mô hình chốt; Chương 4 trình bày các phép so sánh
dẫn tới lựa chọn này.

#### 2.1.3. Các bộ mã hóa đối chiếu: ViSoBERT, XLM-R, BamiBERT

Để biết lựa chọn bộ mã hóa có đúng không, đề tài so sánh thêm ba mô hình, cả ba đều đọc
văn bản chưa tách từ. ViSoBERT [16] học trên văn bản mạng xã hội tiếng Việt và đọc tối đa
512 token. XLM-R [17] bản cơ sở là mô hình đa ngữ, cùng họ với CafeBERT nhưng nhỏ hơn
(768 chiều), đọc tối đa 512 token. BamiBERT [18] là mô hình cho tiếng Việt, đọc tối đa
1.024 token.

#### 2.1.4. Xử lý tin dài: cắt bỏ và cắt đoạn

Mỗi bộ mã hóa chỉ đọc được một số token nhất định. Tin dài hơn thì phải xử lý theo một
trong hai cách.

Cách thứ nhất là cắt bỏ: giữ phần đầu tin vừa đủ giới hạn, bỏ phần còn lại. Cách này
đơn giản, nhưng thông tin ở cuối tin mất hẳn. Ngoài ra, bộ mã hóa nào có giới hạn ngắn
hơn thì đọc ít chữ hơn, nên so sánh các bộ mã hóa với nhau không còn công bằng.

Cách thứ hai là cắt đoạn: chia tin thành nhiều đoạn liên tiếp, mỗi đoạn vừa giới hạn,
cho bộ mã hóa đọc từng đoạn rồi ghép kết quả lại. Với đầu Dense, vectơ của tin là trung
bình vectơ của mọi token trong mọi đoạn. Với đầu RNN, các đoạn được nối lại đúng thứ tự
thành một chuỗi dài. Tin ngắn, vừa một đoạn, cho kết quả y hệt cách cắt bỏ. Cái giá phải
trả là mỗi đoạn được đọc riêng, nên đầu đoạn sau không biết đoạn trước nói gì.

Đề tài dùng cắt đoạn để mọi bộ mã hóa đều đọc trọn tin. Lợi ích đo được của việc này
được trình bày ở mục 4.4.4.

### 2.2. Các kiến trúc đầu mạng

Bộ mã hóa chỉ cho ra vectơ; nó chưa nói tin thuộc ngành nào hay lương bao nhiêu. Phần
làm việc đó gọi là đầu mạng. Đề tài dùng hai loại. Đầu Dense đọc một vectơ duy nhất đại
diện cho cả tin. Đầu RNN đọc cả chuỗi vectơ, từng token một, theo đúng thứ tự trong tin.

#### 2.2.1. Mạng kết nối đầy đủ (Dense)

Mạng kết nối đầy đủ là loại mạng nơ-ron cơ bản nhất: vectơ đầu vào được nhân với ma
trận trọng số, qua một hàm phi tuyến, rồi lặp lại vài lớp như vậy. Trong đề tài, vectơ
của cả tin được lấy bằng cách tính trung bình vectơ các token. Vectơ này được chuẩn hóa
(LayerNorm), rồi đi qua hai lớp ẩn 256 và 128 nút, mỗi lớp dùng hàm kích hoạt GELU và
dropout 0,3. Lớp cuối có 16 nút cho bài phân loại, hoặc 1 nút cho bài lương.

Đầu Dense nhỏ và chạy nhanh. Điểm yếu nằm ở bước lấy trung bình: trung bình thì không
còn thứ tự từ, nên “không yêu cầu kinh nghiệm” và “yêu cầu kinh nghiệm” có thể cho
vectơ khá giống nhau.

#### 2.2.2. BiGRU, BiLSTM và CNN

Mạng hồi quy (RNN) khắc phục điểm yếu trên bằng cách đọc chuỗi lần lượt từ đầu đến cuối,
vừa đọc vừa cập nhật một “trí nhớ” tóm tắt phần đã đọc. LSTM và GRU là hai loại RNN có
thêm các cổng quyết định nên nhớ gì, quên gì, giúp giữ được thông tin qua chuỗi dài. Bản
hai chiều (BiLSTM, BiGRU) đọc thêm một lượt từ cuối về đầu, để mỗi vị trí biết cả phần
trước lẫn phần sau nó. Sau đó, một lớp tích chập một chiều (CNN) quét trên chuỗi kết quả
để bắt các cụm từ ngắn có ý nghĩa.

Đầu RNN của đề tài theo kiến trúc của Tran, Vo và Luu [14]. Chuỗi vectơ token đi song
song qua hai nhánh, một nhánh BiGRU và một nhánh BiLSTM. Mỗi nhánh có một lớp tích chập với
hàm kích hoạt GELU, rồi được tóm lại bằng hai phép gộp: lấy trung bình và lấy giá trị lớn nhất, bỏ qua phần
đệm. Kết quả hai nhánh được ghép lại, chuẩn hóa, rồi đưa qua hai lớp kết nối đầy đủ để
ra kết quả.

#### 2.2.3. Học đa nhiệm

Ngành nghề và mức lương đều được suy ra từ cùng một tin. Học đa nhiệm [7] tận dụng điều
đó: thay vì huấn luyện hai mô hình riêng, đề tài huấn luyện một mô hình có phần thân dùng
chung và hai đầu ra. Khi phần thân phải phục vụ cả hai việc, nó buộc phải học cách biểu
diễn tổng quát hơn, và việc này giúp hạn chế việc học thuộc lòng của việc kia.

Trong đề tài, phần thân (Dense hoặc RNN) tách thành một đầu phân loại 16 ngành và một
đầu ước lượng lương. Với thân RNN, phần dùng chung dừng ở bước ghép hai nhánh; mỗi đầu
ra có lớp chuẩn hóa và hai lớp kết nối đầy đủ riêng. Với thân Dense, phần dùng chung gồm
lớp chuẩn hóa và lớp ẩn 256 nút; mỗi đầu ra có lớp 128 nút riêng. Mô hình chốt của đề tài là mô hình đa nhiệm có phần thân RNN, đọc
vectơ của CafeBERT. Mô hình học bằng cách giảm tổng hai sai số:

L = CE(ngành) + α · SmoothL1(lương),  α = 5        (2.1)

CE là sai số phân loại, SmoothL1 là sai số ước lượng lương (cả hai được giải thích ở mục
2.3). Hệ số α cân bằng độ lớn giữa hai phần. Trong sai số lương, mỗi tin được nhân với một
trọng số theo khoảng lương của nó, để khoảng lương ít tin không bị bỏ quên.
Lương được chia thành bảy khoảng: dưới 6, 6–10, 10–15, 15–20, 20–30, 30–50 và trên 50
triệu đồng. Trọng số của mỗi khoảng tính theo cùng công thức với trọng số lớp ở mục 2.3,
rồi được chuẩn hóa để trung bình bằng 1.

### 2.3. Hàm mất mát cho dữ liệu lệch lớp và lương lệch phải

Hàm mất mát là thước đo mô hình đang sai bao nhiêu; huấn luyện là chỉnh mô hình để con
số này nhỏ dần. Chọn hàm mất mát nào quyết định mô hình “để ý” tới loại lỗi nào.

**Phân loại.** Hàm thường dùng là Cross-Entropy (CE): mô hình càng tự tin vào đáp án sai
thì bị phạt càng nặng. CE coi mọi tin như nhau. Khi một ngành có hàng nghìn tin còn ngành
nhỏ nhất chỉ hơn một trăm tin, mô hình chỉ cần làm tốt ngành lớn là sai số đã thấp, và ngành nhỏ bị bỏ
quên. Mô hình chốt dùng hai điều chỉnh. Một là trọng số lớp: tin của ngành ít mẫu được
tính nặng hơn, theo công thức w ∝ (1 − β)/(1 − βⁿ) với n là số tin của ngành và β = 0,999.
Các trọng số được nhân chung một hệ số để trung bình theo tin bằng 1, nhờ vậy độ lớn của
sai số vẫn ngang CE thông thường. Hai là làm mịn nhãn 0,05: thay vì bắt mô hình tin 100 % vào nhãn, 5 % xác suất được chia
đều cho cả 16 ngành, để một nhãn sai không kéo mô hình đi quá xa.

**Ước lượng lương.** Lương bị lệch phải: phần lớn tin trả mức vừa phải, một ít tin trả
rất cao (mục 3.3.2). Đề tài làm hai việc. Thứ nhất, mô hình không đoán lương trực tiếp
mà đoán log1p(lương); phép log nén các mức lương cao lại gần phần còn lại. Thứ hai, thay
sai số bình phương bằng hàm SmoothL1, tức hàm Huber [8] chia cho tham số β; đề tài dùng
β = 0,1. Sai số bình phương phạt một sai lệch lớn gấp 10 lần nặng gấp 100 lần, nên vài
tin bất thường đủ để kéo lệch cả mô hình. Hàm này phạt theo bình phương khi sai số nhỏ
hơn β, và chỉ phạt tuyến tính khi sai số lớn hơn β.

### 2.4. Xử lý nhãn nhiễu

Nhãn nhiễu là nhãn không khớp với nội dung của mẫu. Có hai dạng cần phân biệt. Dạng thứ nhất là nhãn sai ngẫu nhiên: một số ít mẫu bị gán nhầm, rải rác và không theo quy luật. Mô hình học sâu chịu được dạng này ở mức thấp, vì các mẫu đúng xung quanh vẫn chiếm đa số. Dạng thứ hai là nhãn không nhất quán: cùng một nội dung nhưng được gán vào những lớp khác nhau. Với tin tuyển dụng, nhãn ngành do người đăng tin tự chọn theo cách hiểu riêng, nên dạng thứ hai xuất hiện thường xuyên.

Nhãn không nhất quán tạo ra một mức trần cho mọi mô hình. Khi nhiều tin có cùng văn bản nhưng mang các nhãn khác nhau, mô hình chỉ đọc văn bản đó chỉ trả về được một nhãn cho cả nhóm. Cách tốt nhất là chọn nhãn chiếm đa số trong nhóm, và các tin mang nhãn còn lại chắc chắn bị tính sai. Vì vậy, gom các tin cùng văn bản rồi đoán nhãn đa số của mỗi nhóm cho ra mức trần mà dữ liệu cho phép (mục 2.5.1).

Đề tài không sửa nhãn, mà thử bốn cách thay đổi cách học hoặc cách dự đoán. Cả bốn được thử trên CafeBERT với đầu Dense, mỗi cách 5 lần với 5 hạt giống ngẫu nhiên.

**Nhãn mềm theo nhóm.** Các tin có cùng tiêu đề, mô tả và yêu cầu được gom thành một nhóm g. Thay vì một nhãn duy nhất, đáp án mà mô hình được dạy cho mỗi tin là phân bố nhãn của nhóm chứa nó:

q_k = n_{g,k} / n_g        (2.2)

với n_g là số tin của nhóm g trên tập huấn luyện và n_{g,k} là số tin trong nhóm mang nhãn k. Ví dụ, một nhóm có ba tin, hai tin gán “kinh doanh” và một tin gán “dịch vụ”, thì đáp án của cả ba tin là 2/3 “kinh doanh” và 1/3 “dịch vụ”. Tin không có bản sao, hoặc nhóm chỉ có một nhãn, giữ đáp án một nhãn như cũ. Phân bố q chỉ được tính trên tập huấn luyện, để tập dev không lọt vào quá trình học.

Hàm mất mát vẫn là Cross-Entropy có trọng số lớp như mục 2.3, chỉ thay đáp án một nhãn bằng q:

L = − Σ_k w_k · q_k · log p_k        (2.3)

với p_k là xác suất mô hình gán cho lớp k và w_k là trọng số của lớp k. Làm mịn nhãn 0,05 vẫn được giữ như mô hình gốc.

**Symmetric Cross-Entropy (SCE).** Cross-Entropy có một nhược điểm khi nhãn sai: nếu mô hình đoán đúng nội dung nhưng nhãn lại ghi sai, Cross-Entropy phạt rất nặng và kéo mô hình về phía nhãn sai. SCE cộng thêm một thành phần ngược chiều (RCE), có mức phạt bị chặn trên:

L_{SCE} = α · CE + β · RCE,  RCE = − Σ_k p_k · log y_k        (2.4)

với p là xác suất mô hình dự đoán và y là nhãn. Vì log 0 không xác định, log 0 được thay bằng A = −4. Đề tài dùng α = 0,1 và β = 1.

**Generalized Cross-Entropy (GCE).** GCE là một hàm nằm giữa Cross-Entropy và sai số tuyệt đối:

L_{GCE} = (1 − p_y^q) / q,  q = 0,7        (2.5)

với p_y là xác suất mô hình gán cho nhãn của mẫu. Khi q gần 0, GCE giống Cross-Entropy: học nhanh nhưng dễ bị nhãn sai kéo đi. Khi q = 1, GCE thành sai số tuyệt đối: ít bị nhãn sai ảnh hưởng nhưng học chậm. Giá trị q = 0,7 nằm giữa hai đầu. SCE và GCE vẫn nhân trọng số lớp như mục 2.3, nhưng không dùng làm mịn nhãn.

**Điều chỉnh logit sau huấn luyện.** Cách này không đổi quá trình học mà chỉ đổi bước dự đoán. Mô hình học trên dữ liệu lệch thường thiên vị lớp đông. Khi dự đoán, phần thiên vị đó được trừ bớt:

ŷ = argmax_k (log p_k − τ · log π_k),  τ = 1        (2.6)

với π_k là tỷ lệ lớp k trên tập huấn luyện. Lớp càng đông thì bị trừ càng nhiều. SCE và GCE dùng tham số mặc định của bài báo gốc, còn τ được giữ cố định bằng 1; không tham số nào được tinh chỉnh thêm.

Cách này có một điểm cần lưu ý. Mô hình trong đề tài đã được huấn luyện với trọng số lớp (mục 2.3), tức là tỷ lệ lớp đã được bù một lần trong lúc học. Trừ thêm log π_k khi dự đoán là bù lần thứ hai, và có thể đẩy mô hình sang thiên vị các lớp nhỏ.

Tiêu chí chấp nhận cho cả bốn cách được đặt trước khi xem kết quả: một cách chỉ được giữ nếu macro-F1 trung bình 5 hạt giống trên tập dev tăng ít nhất 0,01 so với mô hình gốc. Kết quả và lý do không chọn được trình bày ở mục 4.6.

### 2.5. Đánh giá và chẩn đoán mô hình

#### 2.5.1. Mốc so sánh: mô hình đối chứng và sai số Bayes

Mốc dưới trả lời câu hỏi “mô hình có hơn cách đoán mò không?”. Đề tài dùng hai mức.
Mức thứ nhất không cần mô hình: luôn đoán ngành đông nhất, hoặc luôn đoán mức lương trung
vị của tập huấn luyện. Mức thứ hai là đầu Dense đơn giản trên cùng vectơ. Mô hình đề xuất
phải vượt cả hai mới đáng kể.

Mốc trên trả lời câu hỏi “tốt nhất có thể đạt bao nhiêu?”. Nếu hai tin giống hệt nhau
mang hai nhãn khác nhau, không mô hình nào đoán đúng được cả hai. Phần sai không thể tránh
này gọi là sai số Bayes. Sai số Bayes không đo trực tiếp được, nên đề tài ước lượng nó từ
dữ liệu: gom các tin cùng nội dung và đo xem nhãn trong nhóm mâu thuẫn tới mức nào
(mục 3.2).

#### 2.5.2. Độ lệch và phương sai

Khi mô hình còn sai, cần biết nó sai vì học chưa đủ hay vì học thuộc lòng. Hai trường hợp
này cần cách sửa ngược nhau.

Độ lệch (bias) là phần sai còn lại ngay trên tập huấn luyện, tức trên chính những tin mô
hình đã được học. Độ lệch cao nghĩa là mô hình chưa học được bài: thiếu khớp. Phương sai
(variance) là phần sai tăng thêm khi chuyển sang tin chưa thấy. Phương sai cao nghĩa là mô
hình học thuộc cả những chi tiết vụn vặt của tập huấn luyện: quá khớp.

Nếu độ lệch lớn, cần mô hình mạnh hơn hoặc học lâu hơn. Nếu phương sai lớn,
cần các biện pháp chống học thuộc như dropout, weight decay, hoặc dừng sớm khi kết quả
trên tập dev không còn tăng. Đề tài đo hai dấu hiệu của phương sai: kết quả
dao động bao nhiêu khi đổi hạt giống ngẫu nhiên, và kết quả trên dev giảm bao nhiêu từ
epoch tốt nhất tới epoch cuối.

#### 2.5.3. Phân tích lỗi, nhãn sai và lệch dữ liệu

Phân tích lỗi nghĩa là mở các tin mô hình đoán sai ra đọc, thay vì chỉ nhìn con số tổng.
Công cụ chính là ma trận nhầm lẫn, cho biết ngành nào hay bị nhầm sang ngành nào, cùng F1
của từng ngành đặt cạnh số tin của ngành đó.

Khi đọc lỗi, cần phân biệt mô hình sai với nhãn sai. Nếu một kiểu tin thường bị gán lúc
vào ngành này, lúc vào ngành kia, thì mô hình sẽ “nhầm” đúng ở chỗ đó, và chính con số
đánh giá cũng bị kéo xuống. Đề tài giữ nguyên nhãn và chỉ đo mức nhiễu, để mọi cải thiện đến từ mô hình chứ không từ việc sửa dữ liệu (mức nhiễu đo ở mục 3.2).

Lệch dữ liệu xảy ra khi tập huấn luyện và tập đánh giá không giống nhau về phân phối.
Khi đó, kết quả trên dev thấp hơn trên train chưa chắc do học thuộc, mà có thể do hai tập
vốn khác nhau. Đề tài so tỷ lệ các ngành giữa các tập, và chấm thêm trên một bộ dữ liệu bên ngoài, VietJobs-37K, để xem mô hình có giữ được kết quả trên dữ liệu không dùng khi huấn luyện (mục 3.2.5 và 4.9).

#### 2.5.4. Chiến lược cải thiện trực giao

Khi sửa mô hình, mỗi lần chỉ nên đổi một thứ. Nếu cùng lúc đổi bộ mã hóa và đổi hàm mất
mát mà kết quả tăng thì không biết được thay đổi nào có tác dụng. Nguyên tắc này gọi là trực
giao hóa: mỗi thay đổi nhắm vào đúng một phần lỗi đã chẩn đoán ở mục 2.5.2, và trong mỗi
lần thử, dữ liệu, cách chia tập và các siêu tham số khác được giữ nguyên. Tập test không
được dùng để chọn mô hình hay siêu tham số; mọi lựa chọn đều dựa trên tập dev.
