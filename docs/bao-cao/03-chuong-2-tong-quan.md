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
hoạt phi tuyến. Trong đề tài, vectơ của tin được gộp bằng trung bình các token, đi qua
LayerNorm, rồi qua hai lớp ẩn 256 và 128 nút với hàm kích hoạt GELU và dropout 0,3. Cuối
cùng là lớp đầu ra 16 nút cho phân loại, hoặc 1 nút cho lương.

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

## 2.5. Hàm mất mát cho dữ liệu lệch lớp và lương lệch phải

### Phân loại ngành

**Vấn đề.** Cross-Entropy (CE) thông thường tính trung bình sai số của các tin. Vì ngành đông có nhiều tin hơn, sai số của ngành đó chiếm phần lớn hàm mất mát. Trước hết, CE đo mức tin cậy của mô hình đối với nhãn đúng:

$$
\ell_i^{\mathrm{CE}}=-\ln p_{i,y_i} \tag{2.2}
$$

Trong đó: $i$ là một tin, $y_i$ là nhãn ngành đúng và $p_{i,y_i}$ là xác suất mô hình gán cho nhãn đúng. Dấu âm làm cho hàm mất mát không âm; xác suất đúng càng nhỏ thì giá trị càng lớn.

Ví dụ, nếu $p_{i,y_i}=0{,}9$, hàm mất mát là $-\ln(0{,}9)=0{,}105$. Nếu xác suất chỉ còn $0{,}1$, giá trị là $-\ln(0{,}1)=2{,}303$, lớn gấp $21{,}9$ lần. Vì vậy, mô hình bị phạt mạnh khi xác suất dành cho đáp án đúng thấp.

**Tăng trọng số cho ngành ít tin.** Đề tài dùng số mẫu hiệu dụng để giảm chênh lệch giữa các ngành. Trọng số thô $u_c$ tăng khi số tin $n_c$ của ngành giảm. Sau đó, các trọng số được chuẩn hóa để trung bình theo số tin bằng $1$:

$$
u_c=\frac{1-\beta}{1-\beta^{n_c}},\qquad
w_c=u_c\,\frac{N_{\mathrm{train}}}{\sum_j n_j u_j},\qquad
N_{\mathrm{train}}=\sum_j n_j,\qquad \beta=0{,}999 \tag{2.3}
$$

Trong đó: $c$ là ngành; $n_c$ là số tin ngành $c$ trong tập `train`; $u_c$ là trọng số thô; $w_c$ là trọng số sau chuẩn hóa; $N_{\mathrm{train}}$ là tổng số tin `train`. Hệ số chuẩn hóa bảo đảm $\sum_c n_cw_c/N_{\mathrm{train}}=1$, nên đổi trọng số lớp không làm tăng thang đo trung bình của hàm mất mát.

Ví dụ trên tập `train` v3 có $21.801$ tin. Ngành nhỏ nhất, nông nghiệp, có $118$ tin; từ đó $u_c=0{,}008980$ và $w_c=6{,}405$. Ngành lớn nhất, kinh doanh, có $3.606$ tin; $u_c=0{,}001028$ và $w_c=0{,}733$. Như vậy, mỗi tin của ngành nhỏ nhất có trọng số lớn gấp $8{,}74$ lần mỗi tin của ngành lớn nhất. Đây là cách mô hình dành thêm ảnh hưởng cho ngành ít mẫu.

**Làm mịn nhãn.** Nhãn trong dữ liệu không phải lúc nào cũng chắc chắn tuyệt đối. Vì vậy, mô hình giữ phần lớn xác suất cho nhãn gốc và chia một phần nhỏ cho các ngành còn lại:

$$
q_{ic}=(1-\varepsilon)\,\mathbb{1}(y_i=c)+\frac{\varepsilon}{K},\qquad
\varepsilon=0{,}05,\qquad K=16 \tag{2.4}
$$

Trong đó: $q_{ic}$ là xác suất mục tiêu của tin $i$ đối với ngành $c$; $\mathbb{1}(y_i=c)$ bằng $1$ khi $c$ là nhãn gốc và bằng $0$ nếu không; $\varepsilon$ là phần xác suất được chia đều; $K$ là số ngành.

Ví dụ, nhãn đúng nhận $0{,}95+0{,}05/16=0{,}953125$. Mỗi nhãn sai nhận $0{,}05/16=0{,}003125$. Cách này giảm yêu cầu tin tuyệt đối vào một nhãn, nhưng vẫn ưu tiên nhãn gốc.

**Cross-Entropy có trọng số lớp và nhãn đã làm mịn.** Hai điều chỉnh trên được đưa vào cùng hàm mất mát phân loại:

$$
L_{\mathrm{ngành}}=-\frac{\displaystyle\sum_{i\in B}\sum_{c=1}^{K}w_cq_{ic}\ln p_{ic}}
{\displaystyle\sum_{i\in B}w_{y_i}} \tag{2.5}
$$

Trong đó: $B$ là lô tin đang được huấn luyện; $w_c$ là trọng số của ngành $c$; $q_{ic}$ là nhãn mục tiêu đã làm mịn; $p_{ic}$ là xác suất mô hình dự đoán; mẫu số là tổng trọng số của nhãn gốc trong lô. Khi lấy trung bình, `CrossEntropyLoss` chia cho tổng này, kể cả khi bật làm mịn nhãn.

Công thức kết hợp ba việc: phạt mạnh dự đoán thiếu tự tin vào nhãn mục tiêu, tăng ảnh hưởng của ngành ít tin và làm mềm nhãn để giảm mức phạt khi nhãn có thể chưa chắc chắn.

Ví dụ, với tin thuộc ngành nhỏ nhất, hệ số của hạng tử ứng với nhãn đúng trong tử số là $w_cq_{ic}=6{,}405\times0{,}953125=6{,}105$. Mẫu số tiếp tục chuẩn hóa theo trọng số của nhãn gốc trong lô.

### Ước lượng lương

**Nén đuôi lương bằng logarit.** Lương có phân bố lệch phải: một số giá trị rất lớn kéo đuôi phân bố dài. Đề tài biến đổi lương trước khi mô hình học:

$$
z_i=\ln(1+y_i) \tag{2.6}
$$

Trong đó: $y_i$ là lương trung điểm của tin $i$, tính theo triệu đồng mỗi tháng; $z_i$ là lương sau biến đổi; $\ln$ là logarit tự nhiên. Trên toàn bộ dữ liệu v3, độ lệch giảm từ $12{,}15$ ở thang lương gốc xuống $0{,}04$ sau `log1p`. Phép biến đổi thu hẹp khoảng cách giữa các mức lương cao, giúp chúng không lấn át phần còn lại khi học.

**Giảm ảnh hưởng của sai số lương lớn.** Bình phương sai số làm một sai lệch lớn có thể lấn át nhiều sai lệch nhỏ. SmoothL1 phạt bình phương khi sai số nhỏ, rồi chuyển sang phạt tuyến tính khi sai số vượt ngưỡng:

$$
\rho_{\delta}(e_i)=\begin{cases}
\dfrac{e_i^2}{2\delta},&|e_i|\leq\delta,\\[4pt]
|e_i|-\dfrac{\delta}{2},&|e_i|>\delta,
\end{cases}\qquad \delta=0{,}1 \tag{2.7}
$$

Trong đó: $e_i=\hat z_i-z_i$ là sai lệch giữa lương dự đoán và lương thật trên thang log; $\hat z_i$ là dự đoán; $\delta$ là ngưỡng chuyển từ phạt bình phương sang phạt tuyến tính. Mô hình chốt dùng $\delta=0{,}1$.

Ví dụ, với $e_i=0{,}05$, SmoothL1 bằng $0{,}0125$, còn sai số bình phương (MSE) bằng $0{,}0025$. Với $e_i=2$, SmoothL1 bằng $1{,}95$, còn MSE bằng $4$. Khi sai số vượt ngưỡng, SmoothL1 tăng tuyến tính thay vì tăng theo bình phương. Do đó, một vài sai số lương rất lớn ít có khả năng chi phối việc cập nhật mô hình.

**Tăng trọng số cho khoảng lương ít tin.** Đề tài chia lương thành bảy khoảng: dưới $6$, $6$–$10$, $10$–$15$, $15$–$20$, $20$–$30$, $30$–$50$ và trên $50$ triệu đồng mỗi tháng. Với mỗi khoảng, trọng số thô dựa trên số tin trong khoảng đó:

$$
v_b=\frac{1-\beta_{\mathrm{eff}}}{1-\beta_{\mathrm{eff}}^{m_b}},\qquad
\beta_{\mathrm{eff}}=0{,}999 \tag{2.8}
$$

Trong đó: $b$ là khoảng lương; $m_b$ là số tin `train` trong khoảng $b$; $v_b$ là trọng số thô. Khoảng ít tin có trọng số thô lớn hơn. Mã nguồn sau đó chuẩn hóa trọng số theo trung bình của các tin `train`:

Ví dụ, với $\beta_{\mathrm{eff}}=0{,}999$, tử số của mỗi khoảng là $1-0{,}999=0{,}001$. Trọng số cuối còn phụ thuộc vào số tin $m_b$ của khoảng đó.

$$
a_i=\frac{v_{b(i)}}{\displaystyle\frac{1}{N_{\mathrm{train,sal}}}\sum_{j\in\mathrm{train,sal}}v_{b(j)}} \tag{2.9}
$$

Trong đó: $b(i)$ là khoảng lương chứa tin $i$; $N_{\mathrm{train,sal}}$ là số tin `train` có nhãn lương; $a_i$ là trọng số cuối cùng của tin $i$. Trên v3, $N_{\mathrm{train,sal}}=21.801$. Ví dụ kiểm tra chuẩn hóa: trung bình $a_i$ trên các tin `train` có lương bằng $1$. Trọng số làm thay đổi mức ảnh hưởng giữa các khoảng mà không đổi mức trung bình.

**SmoothL1 có trọng số khoảng lương.** Sai số lương chỉ được tính trên tin có nhãn lương:

$$
L_{\mathrm{lương}}=\frac{1}{|S_B|+10^{-6}}\sum_{i\in S_B}a_i\rho_{\delta}(e_i) \tag{2.10}
$$

Trong đó: $S_B$ là các tin trong lô hiện tại có nhãn lương; $|S_B|$ là số tin trong tập đó; $a_i$ là trọng số khoảng lương; $\rho_{\delta}(e_i)$ là sai số SmoothL1. Mã nguồn cộng $10^{-6}$ vào mẫu số để tránh chia cho $0$ khi một lô không có nhãn lương. Tin ngoài $S_B$ không đóng góp vào hàm mất mát lương. Nhờ đó, mô hình tập trung hơn vào các khoảng lương ít tin, đồng thời hạn chế ảnh hưởng của sai số rất lớn.

Ví dụ, tin không có nhãn lương không thuộc $S_B$, nên không đóng góp vào tử số hay số mẫu được tính ở mẫu số.

Công thức ghép hai đầu ra đã trình bày ở mục Học đa nhiệm, công thức (2.1).

> **Nguồn số liệu:** `artifacts/eda/ch3-v3.json` (`class_counts.train`, `rows.train`) · `artifacts/eda/ch1-v3.json` (`salary_skew_raw`, `salary_skew_log1p`) · `artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/config.json` (`cw_mode`, `cw_beta`, `label_smoothing`, `beta_sal`, `alpha_sal`) · `src/vietjobs/dl/heads.py` (`class_weights`) · `src/vietjobs/dl/train_mtl.py` (`CrossEntropyLoss`, `SmoothL1Loss`, mẫu số theo mask lương, cách ghép loss) · `src/vietjobs/dl/train_dl.py` (`compute_salary_bin_weights`, bảy khoảng lương).
---

[← Chương 1](02-chuong-1-gioi-thieu.md) · [Chương 3 →](04-chuong-3-phuong-phap.md)
