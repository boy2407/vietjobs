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

Dữ liệu tuyển dụng lệch theo hai kiểu. Một số ngành có nhiều tin hơn hẳn các ngành khác, còn một số mức lương rất cao kéo dài đuôi phân bố về bên phải. Đề tài điều chỉnh hàm mất mát riêng cho từng đầu ra và kết hợp hai phần theo công thức (2.1).

### 2.5.1. Hàm mất mát phân loại ngành

Mô hình có thể gán xác suất rất thấp cho ngành ghi trên tin. Đề tài dùng Cross-Entropy để giá trị mất mát tăng khi xác suất dành cho ngành đó giảm.

$$
\ell_i=-\ln p_{i,t_i} \tag{2.2}
$$

Ký hiệu tᵢ là ngành ghi trên tin. Nếu mô hình gán xác suất 0,9 cho ngành này, giá trị mất mát là −ln(0,9) ≈ 0,105. Nếu xác suất chỉ còn 0,1, giá trị mất mát tăng lên 2,303, gấp 21,9 lần. Khi lấy trung bình với mọi tin có trọng số như nhau, nhóm kinh doanh có 3.606 tin, gấp 30,6 lần nhóm nông nghiệp với 118 tin. Vì vậy, nếu giá trị mất mát trung bình của mỗi tin ở hai nhóm bằng nhau, nhóm kinh doanh sẽ đóng góp nhiều gấp 30,6 lần. [CẦN TRÍCH DẪN]

Chênh lệch số tin khiến ngành đông mẫu dễ chi phối quá trình học, nhất là khi nhiều tin cùng ngành lặp lại thông tin. Số mẫu hiệu dụng E꜀ phản ánh ý tưởng rằng mỗi tin thêm vào mang lại ít thông tin mới hơn tin trước. Đề tài lấy trọng số ban đầu u꜀ bằng nghịch đảo của số mẫu hiệu dụng.

$$
\begin{aligned}
E_c &= \frac{1-\beta^{n_c}}{1-\beta},\\
u_c &= \frac{1-\beta}{1-\beta^{n_c}},\\
w_c &= \frac{u_c}{\displaystyle\frac{1}{N}\sum_j n_j u_j},
\qquad N=\sum_j n_j,\quad \beta=0{,}999.
\end{aligned}
\tag{2.3}
$$

Với β = 0,999, nhóm nông nghiệp có 118 tin, tương ứng 111,4 mẫu hiệu dụng. Nhóm kinh doanh có 3.606 tin, tương ứng 972,9 mẫu hiệu dụng. Trọng số ban đầu lần lượt là 0,008980 và 0,001028. Các trọng số được chia cho mức trung bình tính theo 21.801 tin huấn luyện để giữ trọng số trung bình bằng 1. Sau chuẩn hóa, mỗi tin nông nghiệp có trọng số 6,405, gấp 8,74 lần trọng số 0,733 của một tin kinh doanh. Tính theo tổng trọng số, chênh lệch giữa hai nhóm giảm từ 30,6 lần xuống 3,5 lần. [CẦN TRÍCH DẪN]

Cân bằng số tin vẫn chưa giải quyết được sự không chắc chắn của nhãn. Một tin có thể mang đặc điểm của nhiều ngành, trong khi ngành hiển thị do người đăng chọn. Đề tài làm mịn nhãn bằng cách chia đều một phần xác suất mục tiêu cho cả 16 ngành.

$$
q_{ic}=(1-\varepsilon)\,\mathbb{1}(t_i=c)+\frac{\varepsilon}{K},
\qquad \varepsilon=0{,}05,\quad K=16. \tag{2.4}
$$

Với ε = 0,05, ngành ghi trên tin nhận xác suất mục tiêu 0,953125. Mỗi ngành khác nhận 0,003125. Mô hình vẫn học ưu tiên ngành ghi trên tin mà không phải dồn toàn bộ xác suất vào ngành đó.

Trọng số lớp và làm mịn nhãn xử lý hai vấn đề khác nhau. Để áp dụng cả hai trong cùng một lượt học, đề tài tính hàm mất mát trên lô B, tức nhóm tin được xử lý cùng lúc.

$$
L_{\mathrm{ngành}}=-\frac{\displaystyle\sum_{i\in B}\sum_{c=1}^{K}w_cq_{ic}\ln p_{ic}}
{\displaystyle\sum_{i\in B}w_{t_i}}. \tag{2.5}
$$

Trong công thức, qᵢ꜀ là xác suất mục tiêu sau làm mịn, còn pᵢ꜀ là xác suất mô hình dự đoán cho ngành c. Trọng số w꜀ điều chỉnh phần đóng góp của từng ngành. Mẫu số là tổng trọng số của các ngành ghi trên tin trong lô. Nó thay vai trò của số tin khi lấy trung bình có trọng số, để việc có nhiều tin thuộc ngành ít mẫu không tự làm giá trị mất mát tăng theo tổng trọng số.

### 2.5.2. Hàm mất mát ước lượng lương

Một số mức lương rất cao tạo ra khoảng cách lớn trên thang tiền. Đề tài biến đổi lương trung điểm yᵢ, tính bằng triệu đồng mỗi tháng, sang giá trị zᵢ trước khi huấn luyện.

$$
z_i=\ln(1+y_i). \tag{2.6}
$$

Hai mức lương 10 và 100 triệu đồng cách nhau 90 triệu đồng. Sau biến đổi, chúng lần lượt là 2,40 và 4,62, chỉ còn cách nhau 2,22 trên thang mới. Trên toàn bộ dữ liệu v3, độ lệch của phân bố lương giảm từ 12,15 xuống 0,04. [CẦN TRÍCH DẪN]

Dù đã đổi thang, một vài dự đoán vẫn có thể lệch xa giá trị thực. Nếu lấy bình phương sai số, giá trị mất mát của những tin này tăng rất nhanh. Đề tài dùng SmoothL1 với sai lệch eᵢ = ẑᵢ − zᵢ trên thang logarit và ngưỡng δ = 0,1.

$$
\rho_\delta(e_i)=
\begin{cases}
\dfrac{e_i^2}{2\delta}, & |e_i|<\delta,\\[4pt]
|e_i|-\dfrac{\delta}{2}, & |e_i|\ge\delta,
\end{cases}
\qquad e_i=\hat z_i-z_i,\quad \delta=0{,}1. \tag{2.7}
$$

Khi sai lệch tăng từ 0,5 lên 2, bình phương sai số tăng 16 lần, từ 0,25 lên 4. SmoothL1 chỉ tăng 4,3 lần, từ 0,45 lên 1,95. Sau ngưỡng δ, giá trị mất mát tăng tuyến tính, nên vài dự đoán lệch xa có ít ảnh hưởng hơn đến hàm mất mát của cả lô.

SmoothL1 xử lý sai lệch lớn, nhưng các khoảng lương đông tin vẫn xuất hiện nhiều hơn trong quá trình học. Đề tài chia lương thành bảy khoảng theo các mốc 6, 10, 15, 20, 30 và 50 triệu đồng mỗi tháng. Sau đó, đề tài dùng số mẫu hiệu dụng để tính trọng số cho từng khoảng.

$$
\begin{aligned}
v_b &= \frac{1-\beta}{1-\beta^{m_b}},
\qquad \beta=0{,}999,\\
a_i &= \frac{v_{b(i)}}{\displaystyle\frac{1}{|T|}\sum_{j\in T}v_{b(j)}}.
\end{aligned}
\tag{2.8}
$$

Ký hiệu mᵦ là số tin trong khoảng b, còn aᵢ là trọng số của tin theo khoảng lương chứa nó. Với β = 0,999, đề tài chuẩn hóa trọng số theo 21.801 tin huấn luyện có lương, cùng nguyên tắc với công thức (2.3). Khoảng từ 50 triệu đồng trở lên có ít tin nhất, với 269 tin và trọng số 3,810. Khoảng từ 10 đến dưới 15 triệu đồng có nhiều tin nhất, với 8.684 tin và trọng số 0,899. Với cùng một sai lệch, tin ở khoảng lương cao trong ví dụ đóng góp gấp 4,24 lần vào tổng giá trị mất mát. [CẦN TRÍCH DẪN]

Trọng số khoảng lương xác định mức đóng góp của mỗi tin, nhưng chỉ tin có nhãn lương mới có giá trị để đối chiếu với dự đoán. Đề tài tính trung bình SmoothL1 có trọng số trên Sᵦ, tức tập tin có nhãn lương trong lô B.

$$
L_{\mathrm{lương}}=
\frac{\displaystyle\sum_{i\in S_B}a_i\rho_\delta(e_i)}
{|S_B|}. \tag{2.9}
$$

Trong cách tính này, một tin không công bố lương vẫn có thể góp vào hàm mất mát phân loại nếu có nhãn ngành. Tập huấn luyện v3 chỉ gồm các tin có công bố lương.

**Bảng 2.2. Vấn đề của dữ liệu và cách hàm mất mát xử lý**

| Vấn đề của dữ liệu | Kỹ thuật (công thức) | Tác dụng |
|---|---|---|
| Số tin chênh lệch giữa các ngành | Trọng số theo số mẫu hiệu dụng (2.3) | Tăng ảnh hưởng của mỗi tin thuộc ngành ít mẫu. |
| Nhãn ngành chưa tuyệt đối chắc chắn | Làm mịn nhãn (2.4) | Giữ ưu tiên cho ngành được ghi và dành một phần nhỏ xác suất cho các ngành khác. |
| Phân bố lương lệch phải | Biến đổi logarit (2.6) | Thu hẹp khoảng cách giữa các mức lương cao trên thang huấn luyện. |
| Một vài dự đoán lương lệch xa giá trị thực | SmoothL1 (2.7) | Làm giá trị mất mát tăng tuyến tính khi sai lệch vượt ngưỡng. |
| Số tin chênh lệch giữa các khoảng lương | Trọng số theo khoảng lương (2.8) | Tăng ảnh hưởng của tin ở khoảng lương ít mẫu khi tính hàm mất mát (2.9). |

---

[← Chương 1](02-chuong-1-gioi-thieu.md) · [Chương 3 →](04-chuong-3-phuong-phap.md)
