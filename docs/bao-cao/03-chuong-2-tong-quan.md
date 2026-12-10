[← Chương 1](02-chuong-1-gioi-thieu.md) · [Bảng điều khiển](00-index.md) · [Chương 3 →](04-chuong-3-phuong-phap.md)

# CHƯƠNG 2. CƠ SỞ LÝ THUYẾT

---

## 2.1. Mô tả bài toán

Chương này trình bày nền tảng cho hai bài toán của đề tài: hai công trình liên quan gần
nhất, cách biểu diễn văn bản tiếng Việt thành vectơ, các kiến trúc đầu mạng đọc vectơ
đó, và các hàm mất mát phù hợp với dữ liệu lệch.

### 2.1.1. Phân loại văn bản tin tuyển dụng

Phân loại ngành nghề từ tin tuyển dụng là một trường hợp của phân loại văn bản đa lớp:
cho một đoạn văn bản, gán nó vào đúng một trong K nhãn định trước. Bài toán này khác với
phân loại tin tức hay phân loại cảm xúc ở ba điểm.

Thứ nhất, nhãn do người đăng tin tự chọn chứ không do chuyên gia gán, nên nhiễu nhãn là
bản chất của dữ liệu. Thứ hai, ranh giới giữa các lớp mờ một cách hợp lệ: một tin "Nhân
viên kinh doanh cho khách sạn" có thể thuộc kinh doanh hoặc du lịch – nhà hàng – khách
sạn. Thứ ba, phân bố lớp lệch nặng: tỷ lệ giữa lớp lớn nhất và lớp nhỏ nhất là 25,5:1.

### 2.1.2. Ước lượng mức lương từ văn bản

Ước lượng mức lương là bài toán hồi quy trên đầu vào văn bản, với ba đặc thù.

- **Nhãn khuyết không ngẫu nhiên:** chỉ 71,5 % tin có lương, và tỷ lệ khuyết phụ thuộc
  ngành.
- **Phân bố lệch phải rất nặng:** độ lệch (skewness) của lương thô là 11,90.
- **Nhãn tự nó đã là xấp xỉ:** 92,9 % tin có lương công bố một khoảng chứ không phải một
  con số, và nhãn hồi quy là trung điểm của khoảng đó.

> **Nguồn số liệu:** `artifacts/eda/summary.json` (`imbalance_ratio` = 25,51,
> `disclosure_rate` = 0,7146, `salary.skew` = 11,90, `salary_is_range_share` = 0,9293).

---

## 2.2. Các công trình liên quan

Mục này điểm qua hai công trình gần nhất với đề tài trên dữ liệu tiếng Việt: bài công bố
bộ dữ liệu VietJobs, và bài dự đoán chức danh mà đầu RNN của đề tài kế thừa. Bảng 2.1 ở
cuối mục tóm tắt dữ liệu, phương pháp, kết quả công bố và hạn chế của từng công trình so
với đề tài.

Bộ dữ liệu của đề tài được công bố bởi Phạm Dinh, Nguyễn Huy và El-Haj [13]: 48.092 tin
tuyển dụng thu thập từ TopCV, thuộc 16 nhóm ngành, phủ 34 tỉnh thành. Bài báo chỉ đánh
giá các mô hình ngôn ngữ lớn sinh văn bản (Qwen2.5-7B, Llama-SEA-LION-v3-8B và một số mô
hình khác) ở các chế độ zero-shot, few-shot và tinh chỉnh LoRA. Kết quả tốt nhất cho phân
loại là macro-F1 0,42. Khi chỉ tinh chỉnh trên VietJobs, kết quả tốt nhất cho ước lượng
lương là RMSE 10,60 triệu và R² 0,17. Đầu vào của bài lương chỉ gồm chức danh, loại hợp
đồng, địa điểm, quốc gia và kinh nghiệm, không gồm mô tả công việc. Bài báo không có mốc so
sánh từ bộ mã hóa như PhoBERT, và chia dữ liệu theo tỷ lệ 80/10/10, khác với đề tài, nên
các con số không so sánh trực tiếp được.

Tran, Vo và Luu [14] dự đoán chức danh từ mô tả công việc tiếng Việt dưới dạng phân loại
đa nhãn với 68 chức danh. Họ dùng đầu mạng Bi-GRU‖Bi-LSTM→CNN trên các bộ mã hóa mBERT,
XLM-R, PhoBERT và DistilBERT. Kết quả tốt nhất thuộc về mBERT, với F1 62,20 % trên tập dev
và 47,44 % trên tập test. Đầu RNN của đề tài kế thừa kiến trúc này.

Trong hai công trình trên, chưa công trình nào huấn luyện chung một mô hình cho cả nhóm
ngành lẫn mức lương, so sánh các bộ mã hóa PhoBERT, CafeBERT, ViSoBERT, XLM-R và BamiBERT ở
chế độ đóng băng, hay đọc văn bản mô tả để ước lượng lương trên bộ dữ liệu VietJobs. Đề
tài nhắm vào khoảng trống đó.

**Bảng 2.1: Hệ thống hóa các công trình liên quan**

| STT | Công trình | Dữ liệu & phương pháp | Kết quả công bố | Hạn chế so với đề tài |
|---|---|---|---|---|
| 1 | Phạm Dinh, Nguyễn Huy và El-Haj, 2026 [13] | Bộ VietJobs: 48.092 tin TopCV, 16 nhóm ngành; mô hình ngôn ngữ lớn zero-shot, few-shot và tinh chỉnh LoRA | Phân loại: macro-F1 0,42 (few-shot); lương: RMSE 10,60 triệu, R² 0,17 (tinh chỉnh trên VietJobs) | Không có mốc bộ mã hóa; lương không đọc mô tả công việc; hai bài toán tách riêng |
| 2 | Tran, Vo và Luu, 2021 [14] | Mô tả công việc tiếng Việt, 68 chức danh đa nhãn; Bi-GRU‖Bi-LSTM→CNN trên mBERT, XLM-R, PhoBERT, DistilBERT | F1 62,20 % (dev), 47,44 % (test) với mBERT | Không có lương; đơn nhiệm; không có CafeBERT, ViSoBERT |

> **Nguồn số liệu:** [13] Table 3 (macro-F1 0,42) và bảng kết quả tinh chỉnh, cấu hình
> "Fine-tuned on VietJobs" (RMSE 10,60, R² 0,17); [14] phần tóm tắt, Fig. 3 và Table V.

---

## 2.3. Biểu diễn văn bản bằng mô hình ngôn ngữ tiền huấn luyện

Mô hình ngôn ngữ tiền huấn luyện như BERT [2], xây trên kiến trúc Transformer [1], được
cho đọc rất nhiều văn bản bằng cách tập đoán lại từ bị che. Sau đó nó cho mỗi từ một
vectơ, và vectơ này thay đổi theo câu chứa từ đó. PhoBERT và XLM-R, nền của CafeBERT, đều
được huấn luyện theo cách của RoBERTa [3].

Đề tài không huấn luyện lại các mô hình này. Mỗi tin được đọc một lần, vectơ được lưu lại,
và chỉ phần đầu mạng phía sau được huấn luyện. Nhờ vậy đề tài thử được nhiều bộ mã hóa và
nhiều đầu mạng mà tốn ít máy. Mô hình chốt lấy vectơ là trung bình bốn lớp cuối của
CafeBERT.

### 2.3.1. PhoBERT

PhoBERT [4] là mô hình ngôn ngữ đơn ngữ quy mô lớn đầu tiên được tiền huấn luyện riêng cho
tiếng Việt, theo quy trình của RoBERTa. Hai đặc điểm của PhoBERT quyết định cách xử lý dữ
liệu.

Thứ nhất, PhoBERT được huấn luyện trên văn bản đã tách từ: "nhân viên" là một từ và được
viết thành `nhân_viên`. Đưa văn bản chưa tách từ vào PhoBERT là đưa sai phân bố dữ liệu, và
lỗi này không sinh ra thông báo nào. Đề tài dùng bộ tách từ của thư viện underthesea [5];
một lựa chọn thay thế là VnCoreNLP [6]. Thứ hai, PhoBERT cắt văn bản thành đơn vị con theo
BPE và nhận tối đa 256 token. Đề tài dùng bản `phobert-base-v2`, vectơ 768 chiều.

### 2.3.2. CafeBERT

CafeBERT (`uitnlp/CafeBERT`) là mô hình ngôn ngữ cho tiếng Việt xây dựng trên nền XLM-R
[17] bản large, được giới thiệu cùng bộ đánh giá VLUE [15].

So với PhoBERT, CafeBERT khác ở ba điểm có ảnh hưởng trực tiếp tới đề tài. CafeBERT đọc
văn bản chưa tách từ, vì bộ tách token SentencePiece của XLM-R tự xử lý âm tiết. CafeBERT
nhận chuỗi tới 512 token, nên chỉ 5,7 % tin trong tập dev bị cắt bớt khi mã hóa. CafeBERT
là bộ mã hóa được chọn cho mô hình chốt; quá trình so sánh dẫn tới lựa chọn này được trình
bày ở Chương 5.

### 2.3.3. Các bộ mã hóa đối chiếu: ViSoBERT, XLM-R, BamiBERT

Để kiểm tra lựa chọn bộ mã hóa, đề tài so sánh thêm ba mô hình:

- ViSoBERT [16], mô hình tiền huấn luyện trên văn bản mạng xã hội tiếng Việt;
- XLM-R [17] bản base, mô hình đa ngữ. CafeBERT được xây dựng trên bản large của chính
  mô hình này, nên hai mô hình khác nhau về kích thước (768 so với 1.024 chiều);
- BamiBERT [18], mô hình ngôn ngữ cho tiếng Việt.

ViSoBERT và XLM-R được dùng với 512 token, BamiBERT với 1.024 token. Cả ba đọc văn bản chưa
tách từ.

> **Nguồn số liệu:** `src/vietjobs/dl/encode.py` (`ENCODERS`: tên mô hình, số chiều,
> `segmented`) · `artifacts/dl-mtl-caf-rnn-b01-cw-s42-v2/config.json` (`encoder` =
> cafebert, `max_len` = 512, `last4` = true) ·
> `artifacts/embeddings/cafebert-dev-masked-len512.json` (`truncated_frac` = 0,0572) ·
> `docs/04-results.md` (các run ViSoBERT, XLM-R độ dài 512 và BamiBERT độ dài 1.024).

---

## 2.4. Các kiến trúc đầu mạng

Vectơ từ bộ mã hóa được đưa vào một đầu mạng để ra kết quả cuối. Đề tài thử hai họ đầu
mạng: đầu Dense đọc một vectơ đã gộp cho cả tin, và đầu RNN đọc cả chuỗi vectơ của từng
token. Mỗi đầu có thể dùng riêng cho từng bài toán, hoặc chung cho cả hai trong mô hình đa
nhiệm.

### 2.4.1. Mạng kết nối đầy đủ (Dense)

Mạng kết nối đầy đủ biến đổi vectơ đầu vào qua một chuỗi phép nhân ma trận và hàm kích
hoạt phi tuyến. Mỗi lớp gồm nhiều nơ-ron; mỗi nơ-ron tính ra một con số, nên số nơ-ron
của một lớp là độ dài vectơ mà lớp đó trả ra. Trong đề tài, vectơ của tin được gộp bằng trung bình các token, đi qua
LayerNorm, rồi qua hai lớp ẩn 256 và 128 nơ-ron với hàm kích hoạt GELU và dropout 0,3. Cuối
cùng là lớp đầu ra 16 nơ-ron cho phân loại, hoặc 1 nơ-ron cho lương.

Ưu điểm của đầu Dense là nhỏ và nhanh. Hạn chế là phép gộp trung bình xóa mất thứ tự từ và
các cấu trúc như phủ định.

### 2.4.2. BiGRU, BiLSTM và CNN

Mạng hồi quy (RNN) đọc chuỗi theo thứ tự và giữ một trạng thái ẩn tóm tắt phần đã đọc. LSTM
và GRU là hai biến thể có cổng điều khiển, giúp giữ thông tin qua chuỗi dài. Bản hai chiều
(BiLSTM, BiGRU) đọc chuỗi theo cả hai hướng. Lớp tích chập một chiều (Conv1d) sau đó trích
các mẫu cục bộ trên chuỗi trạng thái ẩn.

Kiến trúc của Tran, Vo và Luu [14] gồm hai nhánh BiGRU và BiLSTM song song. Mỗi nhánh có
một lớp tích chập, rồi qua gộp trung bình và gộp cực đại. Kết quả của hai nhánh được ghép
lại trước lớp Dense cuối.

Đầu RNN của đề tài theo đúng kiến trúc đó. Chuỗi vectơ token đi qua SpatialDropout, rồi đi
song song qua hai nhánh BiGRU và BiLSTM. Mỗi nhánh có một lớp Conv1d riêng, sau đó gộp
trung bình và gộp cực đại có mặt nạ để bỏ phần đệm. Kết quả của hai nhánh được ghép lại, qua
LayerNorm và lớp kết nối đầy đủ. Khác với đầu Dense, đầu RNN đọc trực tiếp chuỗi token nên
giữ được thứ tự từ.

### 2.4.3. Học đa nhiệm

Học đa nhiệm [7] huấn luyện một mạng giải đồng thời nhiều nhiệm vụ qua một phần thân dùng
chung. Nếu các nhiệm vụ chia sẻ tín hiệu, phần thân chung buộc phải học biểu diễn tổng quát
hơn, và mỗi nhiệm vụ đóng vai trò chính quy hóa cho nhiệm vụ kia.

Trong đề tài, phần thân chung (Dense hoặc RNN) tách thành hai đầu: một đầu phân loại 16 lớp
và một đầu ước lượng lương. Hàm mất mát là tổng có trọng số:

$$
L = L_{\text{ngành}} + \alpha L_{\text{lương}},
\qquad \alpha = 5. \tag{2.1}
$$

Trong đó, CE dùng trọng số lớp hiệu dụng và làm mịn nhãn 0,05. SmoothL1 dùng β = 0,1, và
nhân mỗi tin có lương với một trọng số theo khoảng lương của nó. Phần lương chỉ tính trên
các tin có công bố lương, nên mô hình vẫn học phân loại từ cả những tin không có lương.

> **Nguồn số liệu:** `src/vietjobs/dl/heads.py` (`DenseHead`, `BiGruLstmCnn`,
> `MultiTaskRnn`) · `src/vietjobs/dl/train_mtl.py` (`loss = l_cat + alpha_sal * l_sal`,
> `l_sal` chỉ trên tin có lương) ·
> `artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/config.json`
> (`hidden` = 256, `dropout` = 0,3, `spatial_dropout` = 0,2, `alpha_sal` = 5,
> `beta_sal` = 0,1, `cw_mode` = effective, `label_smoothing` = 0,05).

---

## 2.5. Hàm mất mát và cách làm mượt dữ liệu trước khi học

Hàm mất mát là con số đo mô hình đoán sai nhiều hay ít. Mô hình học bằng cách điều chỉnh để con số này nhỏ dần. Dữ liệu có ba vấn đề: số tin giữa các ngành chênh lệch, nhãn ngành chưa chắc chắn và lương lệch phải. Mục này trình bày các hàm mất mát đã dùng và cách làm mượt dữ liệu trước khi mô hình học.

### Hai hàm mất mát cơ bản

Mô hình cần bị phạt khi dành ít niềm tin cho ngành ghi trên tin. Cross-Entropy, tức hàm phạt theo xác suất dành cho đáp án đúng, đáp ứng yêu cầu này. Xác suất ở đây biểu thị phần niềm tin mô hình dành cho một ngành. Mô hình giống người dự đoán chia 100 % niềm tin cho 16 ngành. Chia ít niềm tin cho đáp án đúng thì bị phạt nặng; chia nhiều thì bị phạt nhẹ.

![Công thức (2.2)](cong-thuc-2-3/cong-thuc-2-2.png)

(2.2)

Công thức lấy số đối của logarit tự nhiên của xác suất dành cho ngành ghi trên tin. Ký hiệu ln là logarit tự nhiên, phép đổi thang số được giải thích ở phần “Làm mượt lương”. t_i là ngành ghi trên tin i; p_{i,t_i} là xác suất mô hình dành cho ngành đó. Niềm tin 90 % cho mức phạt 0,105; niềm tin 10 % cho mức phạt 2,303, nặng gấp 21,9 lần.

Khi đoán lương, vài tin bị đoán lệch rất xa có thể kéo cả mô hình theo chúng. Nếu phạt theo bình phương, mức phạt tăng vọt khi lỗi lớn. SmoothL1 là hàm phạt nhẹ lỗi nhỏ và phạt tăng đều với lỗi lớn. Giống một quy tắc chấm điểm, lỗi lớn vẫn bị trừ thêm nhưng mức trừ không tăng vọt.

![Công thức (2.3)](cong-thuc-2-3/cong-thuc-2-3.png)

(2.3)

Công thức dùng bình phương cho lỗi dưới ngưỡng δ và tăng đều theo độ lớn lỗi từ ngưỡng đó trở lên. e_i là lương đoán trừ lương thật trên thang logarit, trình bày ở phần “Làm mượt lương”. Hai giá trị này lần lượt được ký hiệu là ẑ_i và z_i. Dấu |e| chỉ độ lớn lỗi, không xét dấu âm hay dương.

Đề tài dùng δ = 0,1. Khi lỗi tăng từ 0,5 lên 2, lỗi lớn gấp 4 lần. Phạt bình phương tăng 16 lần, từ 0,25 lên 4. SmoothL1 chỉ tăng 4,3 lần, từ 0,45 lên 1,95.

### Làm mượt nhãn ngành

Nếu mọi tin có cùng mức lỗi, ngành kinh doanh với 3.606 tin góp tổng lỗi gấp 30,6 lần ngành nông nghiệp với 118 tin. Khi đó, mô hình dễ ưu tiên học ngành đông tin. Trọng số lớp là hệ số tăng hoặc giảm mức đóng góp của mỗi ngành vào lỗi chung. Giống khi hỏi ý kiến cả lớp, mỗi ý kiến của tổ nhỏ cần nặng hơn để không bị tổ đông lấn át.

Tuy nhiên, hỏi 100 người cùng nhóm có thể nhận nhiều câu trả lời giống nhau. Số mẫu hiệu dụng mô phỏng số câu trả lời thực sự mới, thay vì đếm mọi câu như thông tin mới. Đây là cách quy đổi theo số tin, không phải phép đọc từng tin để xác định thông tin mới.

![Công thức (2.4)](cong-thuc-2-3/cong-thuc-2-4.png)

(2.4)

Công thức cho ngành ít tin trọng số lớn hơn, rồi chia lại để trọng số trung bình trên các tin bằng 1. n_c là số tin ngành c; N = 21.801 là tổng số tin huấn luyện. E_c là số mẫu hiệu dụng; u_c là trọng số trước khi chia lại; w_c là trọng số cuối. Ký hiệu Σ chỉ phép cộng các giá trị theo chỉ số ghi bên dưới. β điều khiển mức giảm giá trị đóng góp của các tin được tính thêm.

Đề tài dùng β = 0,999. Theo phép quy đổi này, 118 tin nông nghiệp có giá trị như 111,4 tin; 3.606 tin kinh doanh như 972,9 tin. Trọng số tương ứng là 6,405 và 0,733, nên mỗi tin nông nghiệp nặng gấp 8,74 lần. Chênh lệch ảnh hưởng giữa hai ngành giảm từ 30,6 lần xuống 3,5 lần.

Cân bằng số tin chưa giải quyết được việc các ngành nghề chồng lấn nhau. Ngay cả người mã hóa nghề chuyên nghiệp cũng chỉ đồng ý với nhau khoảng 51 % ở mức chi tiết [20]. Nhóm tác giả VietJobs cũng nêu việc nhãn gốc chồng lấn và được gán không nhất quán [13]. Ngành trên tin do người đăng tự chọn.

Tin “nhân viên kinh doanh phần mềm” vừa giống kinh doanh vừa giống công nghệ. Vì vậy, đề tài không bắt mô hình chắc chắn 100 % vào một ngành. Làm mịn nhãn là cách giữ phần lớn niềm tin cho nhãn ghi trên tin, rồi chia một phần nhỏ cho các ngành khác.

![Công thức (2.5)](cong-thuc-2-3/cong-thuc-2-5.png)

(2.5)

Công thức giữ phần 1 − ε cho nhãn ghi trên tin và chia đều phần ε cho K ngành. q_ic là phần niềm tin dùng để dạy mô hình cho ngành c của tin i. 𝟙(t_i = c) bằng 1 khi ngành c trùng nhãn trên tin, và bằng 0 khi không trùng. ε là phần được chia đều; K là số ngành.

Đề tài dùng ε = 0,05 và K = 16. Ngành ghi trên tin nhận 95,3125 %, còn mỗi ngành khác nhận 0,3125 %.

Hai điều chỉnh được gộp trong phép tính trên lô B, tức nhóm tin mô hình học cùng lúc. Giống khi tính điểm chung, mức đóng góp của từng thành phần được điều chỉnh trước khi cộng.

![Công thức (2.6)](cong-thuc-2-3/cong-thuc-2-6.png)

(2.6)

Công thức cộng lỗi theo từng tin và từng ngành, với thành phần ngành c nhân w_c. Kết quả được chia cho tổng w_{t_i}. p_ic là xác suất mô hình dành cho ngành c của tin i. Mẫu số cộng trọng số của nhãn ghi trên từng tin trong lô. Cách chia này điều chỉnh thang lỗi theo thành phần nhãn của lô, thay vì chỉ cộng dồn mức phạt. Khi có làm mịn nhãn, từng thành phần ngành nhận trọng số riêng, như tử số của công thức thể hiện.

### Làm mượt lương

Lương lệch phải nghĩa là số ít mức rất cao kéo dài phía lương cao. Đề tài dùng biến đổi logarit để thu hẹp khoảng cách giữa các mức lớn. Cách này gần với so lương theo “gấp mấy lần” thay vì “hơn bao nhiêu tiền”. Từ 10 lên 20 triệu và từ 50 lên 100 triệu đều là gấp đôi. Cộng 1 giúp mức lương 0 vẫn tính được.

![Công thức (2.7)](cong-thuc-2-3/cong-thuc-2-7.png)

(2.7)

Công thức cộng 1 vào mức lương rồi đổi sang thang logarit tự nhiên. y_i là lương trung điểm, tức mức ở giữa khoảng lương công bố, tính bằng triệu đồng mỗi tháng. z_i là giá trị sau biến đổi. Hai mức 10 và 100 triệu cách nhau 90; sau biến đổi là 2,40 và 4,62, chỉ cách nhau 2,22.

Độ lệch mô tả mức nghiêng về một phía của các giá trị; 0 biểu thị sự cân đối theo thước đo này. Trên dữ liệu đã làm sạch, độ lệch của lương giảm từ 12,15 xuống 0,04.

Cùng ý tưởng ở (2.4), đề tài chia lương thành 7 khoảng theo các mốc 6, 10, 15, 20, 30, 50 triệu. Khoảng ít tin nhận trọng số lớn hơn, giống tổ ít người được tăng trọng lượng ý kiến.

![Công thức (2.8)](cong-thuc-2-3/cong-thuc-2-8.png)

(2.8)

Công thức tính trọng số theo số tin trong khoảng lương, rồi chia lại để trung bình trên tập huấn luyện bằng 1. m_b là số tin trong khoảng b; b(i) là khoảng chứa tin i. v_b là trọng số trước khi chia lại; a_i là trọng số cuối của tin i. T gồm 21.801 tin huấn luyện; |T| là số tin trong tập này.

Với β = 0,999, khoảng từ 50 triệu trở lên ít tin nhất, có 269 tin và trọng số 3,810. Khoảng từ 10 đến dưới 15 triệu nhiều tin nhất, có 8.684 tin và trọng số 0,899. Cùng một lỗi, tin trong khoảng lương cao được tính nặng gấp 4,24 lần.

![Công thức (2.9)](cong-thuc-2-3/cong-thuc-2-9.png)

(2.9)

Công thức nhân lỗi SmoothL1 của từng tin với a_i, cộng lại rồi chia cho số tin có lương trong lô. S_B là các tin có lương trong lô B, còn |S_B| là số tin đó. Trên v3, mọi tin đều có lương nên S_B chính là cả lô B.

### Các cách đã thử cho nhãn nhiễu

Cùng một tin có thể được đăng nhiều lần với ngành khác nhau. Khi đó, không thể khẳng định nhãn nào sai vì cả hai có thể hợp lý. Đề tài đã thử bốn cách dưới đây; cả bốn không dùng trong mô hình chốt, và kết quả được trình bày ở mục 4.6.

Nhãn mềm là cách dạy mô hình bằng tỷ lệ các nhãn trong nhóm tin có cùng nội dung. Một tin đăng ba lần có thể được gán hai lần “kinh doanh” và một lần “dịch vụ”. Nhãn thường dạy hai bản “100 % kinh doanh” và một bản “100 % dịch vụ”, tạo các đáp án trái nhau. Nhãn mềm dạy cả ba bản “2/3 kinh doanh, 1/3 dịch vụ”.

Đề tài gom các tin có cùng tiêu đề, mô tả và yêu cầu. Tỷ lệ nhãn chỉ được tính trên tập huấn luyện.

![Công thức (2.10)](cong-thuc-2-3/cong-thuc-2-10.png)

(2.10)

Công thức cộng mức phạt của từng ngành, có tính trọng số lớp và tỷ lệ nhãn của nhóm. q_k là tỷ lệ nhãn k trong nhóm; p_k là xác suất mô hình dành cho ngành k; w_k là trọng số lớp. Đề tài vẫn giữ trọng số lớp và làm mịn nhãn 0,05 khi thử cách này.

Cross-Entropy là một “quy tắc chấm điểm chuẩn” [21]. Với Cross-Entropy thông thường, lỗi trung bình nhỏ nhất khi mô hình đoán đúng tỷ lệ thật. Khi đã có các bản lặp, nhãn thường cũng cung cấp thông tin về tỷ lệ đó [22], [23]. Vì vậy, nhãn mềm không nhất thiết thêm nhiều thông tin; trọng số lớp và làm mịn nhãn còn điều chỉnh đích học thực tế.

Cross-Entropy phạt rất nặng khi mô hình không tin vào nhãn ghi trên tin. Nếu nhãn sai, mô hình có thể bị ép học thuộc cái sai. GCE, viết tắt của Generalized Cross-Entropy, là biến thể giới hạn mức phạt của mỗi tin. Cách này giống chấm thi có mức trừ tối đa cho từng câu, để một đáp án in sai không kéo điểm quá nhiều.

![Công thức (2.11)](cong-thuc-2-3/cong-thuc-2-11.png)

(2.11)

Công thức thay mức phạt logarit bằng mức phạt có giới hạn lớn nhất là 1/q. q là tham số điều chỉnh dạng phạt, khác với tỷ lệ nhãn q_k ở công thức trước. q càng gần 0 thì cách phạt càng giống Cross-Entropy. Khi q = 1, mức phạt bằng phần xác suất còn thiếu, tức 1 − p. Đề tài dùng q = 0,7, nằm giữa hai cách phạt này.

SCE, viết tắt của Symmetric Cross-Entropy, cộng Cross-Entropy với một phần phạt theo chiều ngược lại. Phần ngược đo lượng xác suất mô hình dành cho các ngành không được ghi trên tin. Giống khi chấm đáp án, người chấm xét cả niềm tin vào đáp án được chọn lẫn phần dành cho đáp án khác. Phần phạt ngược cũng có mức tối đa.

![Công thức (2.12)](cong-thuc-2-3/cong-thuc-2-12.png)

(2.12)

Công thức cộng CE_i và RCE_i sau khi nhân với hai hệ số α và β_s. CE_i là Cross-Entropy của tin i; RCE_i là phần phạt ngược. Trong công thức này, q_ik bằng 1 cho ngành ghi trên tin và 0 cho các ngành khác. Vì ln 0 không tính được, đề tài thay nó bằng hằng số A. Khi nhãn chỉ có một ngành, phần ngược bằng −A nhân phần xác suất ngoài ngành đó.

Đề tài dùng α = 0,1; β_s = 1; A = −4. α ở đây là hệ số riêng của SCE, khác hệ số gộp hai bài toán tại (2.1). β_s được viết riêng để không nhầm với β = 0,999 ở (2.4). GCE và SCE giữ tham số mặc định của bài báo gốc, không điều chỉnh. Cả hai vẫn giữ trọng số lớp và không dùng làm mịn nhãn.

Điều chỉnh logit là cách sửa điểm chọn ngành sau khi học, không thay đổi quá trình học. Trong cách này, logarit xác suất đóng vai trò điểm để so sánh các ngành. Giống bù điểm cho nhóm ít người, cách này trừ bớt phần thiên vị về ngành đông tin.

![Công thức (2.13)](cong-thuc-2-3/cong-thuc-2-13.png)

(2.13)

Công thức lấy điểm logarit của từng ngành rồi trừ phần phụ thuộc tỷ lệ ngành. Ngành có giá trị lớn nhất được chọn. π_k là tỷ lệ ngành k trong tập huấn luyện; argmax nghĩa là chọn ngành có giá trị lớn nhất. Đề tài dùng τ = 1, tức giữ nguyên mức điều chỉnh theo logarit tỷ lệ. Ngành càng hiếm thì ln π_k càng âm, nên được cộng thêm càng nhiều điểm. Mô hình đã có trọng số lớp ở (2.4), nên bù lệch lần nữa có thể khiến mô hình thiên về ngành nhỏ.

Hai phần mất mát của mô hình chốt được gộp theo (2.1) ở mục 2.4.3, với α = 5. Phần ngành dùng Cross-Entropy, trọng số lớp và làm mịn nhãn. Phần lương dùng SmoothL1, biến đổi logarit và trọng số khoảng lương.

**Bảng 2.2. Các kỹ thuật xử lý dữ liệu lệch và nhãn nhiễu**

| Kỹ thuật (công thức) | Vấn đề nó xử lý | Nói ngắn gọn | Mô hình chốt có dùng không |
|---|---|---|---|
| Cross-Entropy (2.2). | Mô hình dành ít niềm tin cho ngành ghi trên tin. | Niềm tin dành cho đáp án đúng càng thấp thì mức phạt càng lớn. | Có |
| SmoothL1 (2.3). | Một vài dự đoán lương có thể lệch rất xa. | Lỗi lớn bị phạt tăng đều thay vì tăng vọt. | Có |
| Trọng số lớp (2.4). | Các ngành có số tin chênh lệch lớn. | Mỗi tin thuộc ngành ít mẫu được tính nặng hơn. | Có |
| Làm mịn nhãn (2.5). | Ngành ghi trên tin có thể chưa chắc chắn. | Một phần nhỏ niềm tin được chia cho các ngành khác. | Có |
| Biến đổi logarit (2.7). | Một số mức lương rất cao tạo khoảng cách tiền lớn. | Thang mới thu hẹp khoảng cách giữa các mức lương lớn. | Có |
| Trọng số khoảng lương (2.8). | Các khoảng lương có số tin chênh lệch lớn. | Tin thuộc khoảng ít mẫu được tính nặng hơn. | Có |
| Nhãn mềm (2.10). | Cùng nội dung có thể được gán nhiều ngành. | Các bản lặp cùng học tỷ lệ nhãn của nhóm. | Đã thử |
| GCE (2.11). | Nhãn sai có thể khiến một tin bị phạt quá nặng. | Mức phạt của mỗi tin được giới hạn. | Đã thử |
| SCE (2.12). | Mô hình có thể học theo nhãn không đáng tin. | Cross-Entropy được cộng với phần phạt ngược có giới hạn. | Đã thử |
| Điều chỉnh logit (2.13). | Bước chọn đáp án có thể nghiêng về ngành đông tin. | Điểm của ngành hiếm được tăng trước khi chọn đáp án. | Đã thử |
---

[← Chương 1](02-chuong-1-gioi-thieu.md) · [Chương 3 →](04-chuong-3-phuong-phap.md)
