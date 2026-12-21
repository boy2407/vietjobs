# Thực nghiệm tỷ lệ bất nhất nhãn và hướng dẫn chỉnh sửa Chương 1–5

Ngày chạy: 2026-12-21. Bản Doc đối chiếu: xuất ngày 2026-12-21, sửa lần cuối 2026-12-21T03:08:07Z (`doc/doc.txt`). Tài liệu này không sửa báo cáo gốc. Nó là bản đề xuất để tác giả duyệt, rồi `/viet-lai` ghi vào repo và Doc.

> Nguồn số liệu: `experiments/label_inconsistency/results/ir_results.csv`, `results/checks.json` (chạy `analysis.py` ngày 2026-12-21). Điểm train, dev của mô hình chốt: `artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/metrics_train.json`. Mốc macro-F1 cũ: `artifacts/eda/t24-ceiling.json`.

## 1. Kết quả thực nghiệm

### 1.1. Thiết kế đã chạy

- Tập: train của lược đồ v3 (`splits-sal17-11c`), 21.801 tin, 16 lớp. Không đọc dev, test. Không bỏ tin trùng trước khi đo. Không có ô NaN; ô trống là chuỗi rỗng nên không bị groupby bỏ.
- Gom nhóm: các tin giống hệt nhau trên mọi trường của cấu hình. Không dùng so khớp mờ, cosine hay phân cụm. Nhãn không nằm trong khóa.
- Công thức: IC_g = N_g − max_c n_{g,c}; IR = Σ IC_g / N; trần = 1 − IR = Σ max_c n_{g,c} / N; IR có điều kiện = Σ IC_g của nhóm ≥ 2 tin / số tin thuộc nhóm ≥ 2 tin.
- Hai họ văn bản, vì phép đo 0,8079 cũ và mô hình chốt đọc hai họ cột khác nhau:
  - Họ A: bản đã tách từ, chưa che lương. Đây là khóa của `scripts/t24_ceiling.py`.
  - Họ M: đúng tiền xử lý của mô hình chốt `dl-mtl-cafebert-rnn-sal17chunk-h256-s42`. CafeBERT đọc họ `masked`, chưa tách từ (`dl/encode.py`, `segmented=False`).
- Exp5: chuỗi đầu vào của mô hình sau khi tách bằng SentencePiece của CafeBERT. Mô hình cắt đoạn 512 token nên không token nào bị bỏ. Do torch trong `.venv-dl` hỏng, Exp5 dùng thẳng tệp `sentencepiece.bpe.model`, không qua tokenizer của Hugging Face.

### 1.2. Bảng kết quả, họ M (tiền xử lý của mô hình chốt)

| Cấu hình | Nhóm | Nhóm 1 tin | Nhóm ≥ 2 tin | Tin thuộc nhóm ≥ 2 | Độ phủ trùng | Nhóm > 1 nhãn | Tin trong nhóm mâu thuẫn | Tin bất nhất tối thiểu | IR | Trần accuracy | IR có điều kiện | Cỡ nhóm TB | Cỡ nhóm lớn nhất |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Exp1 Tiêu đề | 7.984 | 4.312 | 3.672 | 17.489 | 80,22 % | 3.038 | 15.699 | 6.567 | 30,12 % | 69,88 % | 37,55 % | 2,73 | 479 |
| Exp2 + mô tả | 15.757 | 11.046 | 4.711 | 10.755 | 49,33 % | 3.977 | 9.213 | 4.640 | 21,28 % | 78,72 % | 43,14 % | 1,38 | 17 |
| Exp3 + yêu cầu | 16.488 | 12.196 | 4.292 | 9.605 | 44,06 % | 3.624 | 8.208 | 4.127 | 18,93 % | 81,07 % | 42,97 % | 1,32 | 17 |
| Exp4 11 trường | 21.175 | 20.570 | 605 | 1.231 | 5,65 % | 507 | 1.034 | 519 | 2,38 % | 97,62 % | 42,16 % | 1,03 | 4 |
| Exp5 token CafeBERT | 21.174 | 20.568 | 606 | 1.233 | 5,66 % | 507 | 1.034 | 519 | 2,38 % | 97,62 % | 42,09 % | 1,03 | 4 |

### 1.3. Bảng kết quả, họ A (khóa của phép đo cũ)

| Cấu hình | Nhóm | Nhóm 1 tin | Độ phủ trùng | Nhóm > 1 nhãn | Tin bất nhất tối thiểu | IR | Trần accuracy | IR có điều kiện |
|---|---|---|---|---|---|---|---|---|
| Exp1 | 7.957 | 4.285 | 80,34 % | 3.038 | 6.578 | 30,17 % | 69,83 % | 37,55 % |
| Exp2 | 15.702 | 10.957 | 49,74 % | 4.006 | 4.684 | 21,49 % | 78,51 % | 43,19 % |
| Exp3 | 16.410 | 12.068 | 44,64 % | 3.665 | 4.187 | 19,21 % | **80,79 %** | 43,02 % |
| Exp4 | 21.154 | 20.528 | 5,84 % | 524 | 536 | 2,46 % | 97,54 % | 42,11 % |

Họ A Exp4 trộn hai kiểu tiền xử lý (ba trường chính đã tách từ, tám trường phụ chưa tách). Vì vậy bảng cho báo cáo nên dùng họ M.

### 1.4. Kiểm tra

| Kiểm tra | Kết quả |
|---|---|
| Công thức trên dữ liệu giả (`test_analysis.py`, 4 test) | Đạt |
| IR + trần = 1 ở mọi dòng | Đạt |
| Cùng N = 21.801 ở mọi cấu hình; tổng cỡ nhóm = N | Đạt |
| Tái lập 0,8079 (họ A Exp3; gom theo bộ ba trường hay theo chuỗi nối " . " đều ra 16.410 nhóm) | Đạt: IR 0,1921, trần 0,8079 |
| IR không tăng, số nhóm không giảm từ Exp1 tới Exp4, cả hai họ | Đạt |
| Họ M Exp4 khớp số đã ghi ở §4.8.2 (507 nhóm, 1.034 tin) | Đạt |

Cơ sở toán học của tính đơn điệu: thêm trường làm mỗi nhóm cũ g vỡ thành các nhóm con h. Với mọi lớp c, n_{g,c} = Σ_h n_{h,c}. Do đó max_c n_{g,c} ≤ Σ_h max_c n_{h,c}. Cộng theo g, tổng các max không giảm, nên trần không giảm và IR không tăng. Điều này cần cùng tập tin và khóa mới chỉ chia nhỏ khóa cũ. Exp5 không lồng trong Exp4: tách token có thể gộp hai chuỗi khác nhau. Thực tế nó gộp đúng một cặp (21.175 → 21.174 nhóm) mà IR không đổi.

Họ M Exp3 cho trần 0,8107, khác 0,8079 của họ A 0,0028. Nguyên nhân là tiền xử lý: che lương và không tách từ làm vài chuỗi khác nhau thành giống nhau, hoặc ngược lại (16.488 so với 16.410 nhóm). Không có nguyên nhân nào từ tập train, NaN hay quy tắc loại trùng.

### 1.5. Phát hiện chính

1. Thêm mô tả làm IR giảm nhiều nhất: từ 30,12 % xuống 21,28 % (họ M). Thêm yêu cầu giảm tiếp 2,35 điểm phần trăm, còn 18,93 %.
2. Thêm tám trường phụ đưa IR xuống 2,38 %. Số nhóm một tin tăng từ 12.196 lên 20.570 (thêm 8.374). Độ phủ trùng giảm từ 44,06 % xuống 5,65 %.
3. IR có điều kiện gần như không đổi: 42,97 % ở ba trường, 42,16 % ở 11 trường, 42,09 % ở token. Trong các nhóm còn so được, tỷ lệ tin trái nhãn đa số vẫn như cũ. IR giảm vì còn ít nhóm để so, không phải vì nhãn nhất quán hơn.
4. Có hai cách hiểu cho kết quả 3. Cách thứ nhất: tám trường phụ tách được các tin thật sự khác nghề. Cách thứ hai: chúng chỉ làm các tin đăng lại khác nhau ở chi tiết như địa điểm, phúc lợi. IR không phân biệt được hai cách này. Nhưng IR có điều kiện không giảm, nên không có dấu hiệu tám trường phụ làm các nhóm còn lại nhất quán hơn.
5. Bước làm sạch đã bỏ các tin trùng trên 17 cột mà khác nhãn (§3.2.1). Vì 11 trường là một phần của 17 cột, IR ở 11 trường đã bị kéo thấp sẵn bởi bước này.

### 1.6. Khoảng cách của mô hình chốt trên train

Accuracy của mô hình chốt: train 0,6805, dev 0,6775. Khoảng train–dev 0,0029.

| Mốc trần accuracy (train) | Giá trị | Khoảng cách tới train (0,6805) |
|---|---|---|
| Ba trường, họ A (số đang dùng) | 0,8079 | 0,1275 |
| Ba trường, họ M | 0,8107 | 0,1302 |
| 11 trường, đúng đầu vào mô hình (Exp4/Exp5, họ M) | 0,9762 | 0,2957 |

Ở mọi mốc, khoảng cách tới trần lớn hơn nhiều so với khoảng train–dev. Vì vậy nhận định "phần sai của bài toán ngành nằm chủ yếu ngay trên train" vẫn đứng, và còn mạnh hơn với mốc 11 trường. Nhưng khoảng này không phải độ lệch theo lý thuyết, vì trần là đại lượng đo trên chính train và coi mọi tin một-nhóm là đoán đúng được.

## 2. Trả lời trực tiếp

1. IR thực tế (họ M): tiêu đề 30,12 %; + mô tả 21,28 %; + yêu cầu 18,93 %; 11 trường 2,38 %; token CafeBERT 2,38 %.
2. Trần accuracy (họ M): 69,88 %; 78,72 %; 81,07 %; 97,62 %; 97,62 %. Họ A Exp3 vẫn là 80,79 %.
3. Có nên giữ 0,8079? Giữ được như một kết quả đúng và tái lập được, nhưng phải đổi phạm vi: đó là trần accuracy trên train của một bộ đoán chỉ đọc ba trường chính (bản tách từ, chưa che lương). Không gọi nó là "mức cao nhất mà dữ liệu cho phép", và không gọi nó là trần của mô hình 11 trường. Nếu báo cáo chuyển sang họ M cho nhất quán với mô hình, số ba trường là 0,8107. Tác giả chọn một trong hai, và dùng một số duy nhất trong cả báo cáo.
4. Có đủ cơ sở chọn ba trường để phân tích nhãn? Có, với hai lý do đo được. Ba trường giữ 44,06 % số tin trong nhóm so được, còn 11 trường chỉ còn 5,65 %. Và IR có điều kiện gần như bằng nhau ở hai cấu hình, nên ba trường không làm phép đo bi quan hơn trên các nhóm so được. Lý do nội dung (ba trường nói người được tuyển làm việc gì) chỉ là lý do phụ.
5. Mốc cho mô hình 11 trường: trần đúng phạm vi là 0,9762 (Exp5). Mốc này rất lỏng vì 94,35 % số tin không có bản trùng để so. Nên báo cả hai: 0,9762 là trần đúng đầu vào nhưng gần như không ràng buộc; 0,8079 (hoặc 0,8107) là mức nhất quán của nhãn theo nội dung công việc.
6. High bias, high variance?
   - Ngành: có cơ sở nói phần sai chủ yếu nằm ngay trên train. Khoảng tới trần là 0,1275–0,2957 tùy mốc, còn khoảng train–dev là 0,0029 accuracy, 0,0550 macro-F1. Không có cơ sở gọi đó là "độ lệch" theo nghĩa lý thuyết.
   - Lương: MAE dev 3,480 so với train 1,051 (gấp 3,3 lần). Đây là dấu hiệu quá khớp.
   - Cả hai kết luận dựa trên một lần chạy của mô hình chốt. Độ dao động theo seed của đầu RNN chưa đo.
7. Các câu cần sửa: xem mục 5.

## 3. Tài liệu đã xác minh

Các mục dưới đây đã được mở đọc trong ghi chép `research_notes/Trần nhãn từ tin trùng nội dung/` (2026-12-12). Không tạo thêm DOI hay tác giả nào.

| Tài liệu | Đã đọc | Dùng cho | Đường dẫn |
|---|---|---|---|
| [24] Liu & Setiono 1997, "Feature selection via discretization", IEEE TKDE 9(4):642–645 | Toàn văn tr. 642–643 | Định nghĩa inconsistency count, inconsistency rate (tr. 643) | https://sci2s.ugr.es/keel/pdf/algorithm/articulo/1997-Liu-IEEETKDE.pdf |
| [25] Gordon et al. 2021, "The disagreement deconvolution", CHI '21 | Toàn văn | Bộ đoán oracle trả nhãn đa số của mỗi mẫu là cận trên của mọi bộ phân loại (§3) | https://katezhou.github.io/assets/publications/2021_disagreement_deconvolution/paper.pdf |
| Ishida et al. 2023, "Is the performance of my deep network too good to be true?", ICLR 2023, arXiv:2202.00395 | Bản HTML ar5iv | Định nghĩa sai số Bayes; ước lượng cắm-vào bị lệch khi nhóm nhỏ (Thm. 3.3) | https://arxiv.org/abs/2202.00395 |
| Frénay & Verleysen 2014, "Classification in the presence of label noise: a survey", IEEE TNNLS 25(5):845–869, doi 10.1109/TNNLS.2013.2292894 | Toàn văn | Khái niệm nhãn nhiễu, nguồn nhiễu (gồm tính chủ quan của lớp) | https://research.dial.uclouvain.be/handle/2078.5/254107 |
| Weka `ConsistencySubsetEval` | Trang tài liệu | Độ nhất quán của tập con không thấp hơn của tập đầy đủ (dẫn Liu & Setiono ICML 1996) | https://weka.sourceforge.io/doc.stable/weka/attributeSelection/ConsistencySubsetEval.html |

Chưa xác minh, không nên dẫn: Dash & Liu 2003 (Artificial Intelligence 151) — chỉ thấy đoạn trích tìm kiếm; Liu & Setiono ICML 1996 — chỉ biết qua tài liệu Weka; bản thảo Research Square rs-11569047 — chưa đọc văn bản.

Không tài liệu nào gọi 1 − IR là "trần accuracy thực nghiệm". Báo cáo phải trình bày đó là hệ quả do đề tài suy ra từ [24] và [25].

## 4. Nội dung đề xuất cho từng chương

Văn phong theo `docs/bao-cao/quy-uoc-viet.md`. Số theo kiểu Việt. Các số lấy từ họ M, trừ chỗ ghi rõ họ A.

### 4.1. Chương 2 — mục mới 2.4.4 (mục 2.4.4 cũ thành 2.4.5)

**2.4.4. Mức độ bất nhất nhãn và giới hạn accuracy thực nghiệm**

Nhãn nhiễu là nhãn quan sát được khác nhãn đúng của mẫu. Nguồn nhiễu gồm người gán nhãn sai, thông tin không đủ để quyết định, và bản thân các lớp mang tính chủ quan [27]. Nhãn bất nhất là một trường hợp hẹp hơn và đo được trực tiếp: hai mẫu có đầu vào giống hệt nhau nhưng mang nhãn khác nhau. Nhãn bất nhất không đồng nghĩa với nhãn sai. Một nhãn sai nằm ở mẫu không có bản trùng thì không lộ ra, còn hai nhãn khác nhau trên cùng đầu vào có thể đều hợp lý khi các lớp chồng lấn.

Liu và Setiono [24] lượng hóa sự bất nhất như sau. Các mẫu giống nhau trên tập đặc trưng được chọn hợp thành một nhóm g có N_g mẫu, trong đó n_{g,c} mẫu thuộc lớp c. Số mẫu bất nhất của nhóm là

  IC_g = N_g − max_c n_{g,c}  (2.7)

và tỷ lệ bất nhất trên toàn tập N mẫu là

  IR = Σ_g IC_g / N.  (2.8)

Nhóm chỉ có một mẫu có IC_g = 0 nhưng vẫn được tính vào N.

Từ (2.8), đề tài suy ra một giới hạn accuracy. Một bộ phân loại tất định chỉ đọc tập đặc trưng đó phải trả cùng một nhãn cho mọi mẫu trong nhóm g. Nếu nó trả nhãn c, nó đúng n_{g,c} mẫu, không quá max_c n_{g,c}. Cộng theo mọi nhóm, accuracy của nó trên chính tập này không vượt

  Acc_max = Σ_g max_c n_{g,c} / N = 1 − IR,  (2.9)

và bộ đoán trả nhãn đa số của mỗi nhóm đạt đúng mức này. Gordon và cộng sự gọi bộ đoán nhãn đa số là cận trên của mọi bộ phân loại khi nhãn bất đồng [25]. Tên gọi "trần accuracy thực nghiệm" và công thức (2.9) là hệ quả do đề tài suy ra, không phải phát biểu của [24].

Giới hạn (2.9) phụ thuộc vào tập đặc trưng. Thêm một đặc trưng làm mỗi nhóm vỡ thành các nhóm nhỏ hơn. Vì tổng các giá trị lớn nhất của nhóm con không nhỏ hơn giá trị lớn nhất của tổng, IR không tăng và Acc_max không giảm. Khi gần như mọi mẫu trở thành duy nhất, IR tiến về 0, dù nhãn không tốt hơn. Vì vậy cần báo kèm độ phủ trùng, tức tỷ lệ mẫu thuộc nhóm có ít nhất hai mẫu, và IR có điều kiện, tính riêng trên các nhóm đó.

Phép đo có ba giới hạn. Thứ nhất, nó chỉ thấy bất nhất trong các nhóm trùng; nhãn sai ở mẫu duy nhất không được tính. Thứ hai, Acc_max đo trên chính tập đã dùng để gom nhóm, nên không phải giới hạn accuracy trên dữ liệu mới, và không phải sai số Bayes: ước lượng cắm-vào như vậy bị lệch khi nhóm nhỏ [28]. Thứ ba, nó là giới hạn của accuracy. Macro-F1 của bộ đoán đa số đổi theo cách chọn nhãn khi hòa, nên không suy ra trần macro-F1 từ IR.

Tài liệu mới cần thêm vào danh mục, đánh số tiếp theo [26]:
- [27] B. Frénay and M. Verleysen, "Classification in the presence of label noise: A survey," IEEE Transactions on Neural Networks and Learning Systems, vol. 25, no. 5, pp. 845–869, 2014, doi: 10.1109/TNNLS.2013.2292894.
- [28] T. Ishida, I. Yamane, N. Charoenphakdee, G. Niu, and M. Sugiyama, "Is the performance of my deep network too good to be true? A direct approach to estimating the Bayes error in binary classification," in Proc. Int. Conf. Learning Representations (ICLR), 2023. arXiv:2202.00395.

Sửa kèm ở 2.4.2: câu "Đề tài đo độ lệch bằng khoảng từ mốc tham chiếu, tức điểm cao nhất mà nhãn hiện có cho phép (mục 4.6), tới điểm trên train" đổi thành "Đề tài dùng khoảng từ trần accuracy thực nghiệm (mục 2.4.4) tới điểm trên train làm chỉ báo gần đúng cho độ lệch. Khoảng này không bằng độ lệch lý thuyết, vì trần được đo trên chính train."

Sửa kèm ở 2.4.3: "và trần do nhãn được đo ở mục 4.6" đổi thành "và mức bất nhất của nhãn được đo ở mục 3.3.6".

### 4.2. Chương 3 — mục mới 3.3.6 (mục từ đặc trưng thành 3.3.7)

**3.3.6. Mức độ bất nhất nhãn ngành và giới hạn accuracy thực nghiệm**

Mục này đo trên train (21.801 tin), không trên toàn bộ 30.279 tin như các mục khác của 3.3, vì giới hạn accuracy chỉ có nghĩa với tập mô hình học. Dev và test không được dùng.

*Mục đích.* Phép đo trả lời hai câu hỏi. Nhãn ngành nhất quán đến đâu giữa các tin có cùng nội dung? Và số trường đầu vào ảnh hưởng thế nào tới khả năng thấy được sự bất nhất đó?

*Thiết kế.* Văn bản đi qua đúng tiền xử lý của mô hình chốt: che lương, không tách từ (mục 3.2.2). Bốn cấu hình lồng nhau: tiêu đề; thêm mô tả; thêm yêu cầu; đủ 11 trường. Cấu hình thứ năm là chuỗi 11 trường sau khi tách token bằng bộ tách của CafeBERT; mô hình chia tin dài thành đoạn 512 token nên không token nào bị bỏ. Các tin được gom khi mọi trường của cấu hình giống hệt nhau. Không bỏ tin trùng trước khi đo, không dùng so khớp gần đúng. Công thức là (2.7)–(2.9) ở mục 2.4.4.

**Bảng 3.x: Mức độ bất nhất nhãn theo tập trường đầu vào (train, 21.801 tin)**

| Cấu hình đầu vào | Số nhóm | Nhóm có nhiều nhãn | Tin thuộc nhóm lặp (%) | IR (%) | Trần accuracy (%) | IR có điều kiện (%) |
|---|---|---|---|---|---|---|
| Tiêu đề | 7.984 | 3.038 | 80,22 | 30,12 | 69,88 | 37,55 |
| + mô tả | 15.757 | 3.977 | 49,33 | 21,28 | 78,72 | 43,14 |
| + yêu cầu | 16.488 | 3.624 | 44,06 | 18,93 | 81,07 | 42,97 |
| 11 trường | 21.175 | 507 | 5,65 | 2,38 | 97,62 | 42,16 |
| 11 trường sau tách token | 21.174 | 507 | 5,66 | 2,38 | 97,62 | 42,09 |

Hình 3.x (`figures/hinh-ir-theo-cau-hinh.png`) và Hình 3.y (`figures/hinh-do-phu-nhom-lap.png`) vẽ hai cột IR và tin thuộc nhóm lặp. Nếu muốn gọn, bỏ hai hình vì bảng đã đủ.

*Nhận xét.* Thêm mô tả làm IR giảm từ 30,12 % xuống 21,28 %. Thêm yêu cầu chỉ giảm thêm 2,35 điểm phần trăm. Khi thêm tám trường phụ, IR còn 2,38 % và trần lên 97,62 %. Nhưng số nhóm một tin tăng thêm 8.374, và tỷ lệ tin còn có bản trùng để so giảm từ 44,06 % xuống 5,65 %.

IR có điều kiện cho biết IR giảm vì lý do nào. Ở ba trường và ở 11 trường, khoảng 42–43 % số tin trong các nhóm lặp trái với nhãn đa số của nhóm. Như vậy IR giảm vì còn ít nhóm để so, không phải vì nhãn nhất quán hơn. Tám trường phụ có thể tách được một số tin thật sự khác nghề, nhưng số liệu này không phân biệt được trường hợp đó với trường hợp tin đăng lại chỉ khác địa điểm hay phúc lợi. Ngoài ra, bước làm sạch đã bỏ các tin trùng trên 17 cột mà khác nhãn (mục 3.2.1), nên IR ở 11 trường đã bị kéo thấp sẵn.

Vì vậy đề tài dùng ba trường chính để đánh giá độ nhất quán của nhãn. Ở cấu hình này, 44,06 % số tin có bản trùng để đối chiếu, và cứ 100 tin thì ít nhất 19 tin trái nhãn với một tin cùng nội dung. Bộ đoán chỉ đọc ba trường này không vượt accuracy 0,8107 trên train. Mô hình chốt đọc 11 trường; giới hạn đúng với đầu vào của nó là 0,9762, nhưng giới hạn này gần như không ràng buộc vì 94,35 % số tin không có bản trùng.

*Giới hạn của phép đo.* Tin không có bản trùng luôn có IC bằng 0, nên IR thấp không bảo đảm nhãn tốt. Nhãn bất nhất không đồng nghĩa với nhãn sai. IR phụ thuộc vào tập trường được chọn. Trần đo trên train, không phải giới hạn trên dữ liệu mới. Không suy ra trần macro-F1 từ IR.

> Nguồn số liệu: `experiments/label_inconsistency/results/ir_results.csv` (họ `M_model_input`), chạy 2026-12-21.

Lưu ý về số: phép đo cũ ở mục 4.6 dùng bản tách từ, chưa che lương, và cho 0,8079. Tiền xử lý của mô hình cho 0,8107. Báo cáo chỉ nên dùng một số. Đề xuất dùng 0,8107 vì nó cùng tiền xử lý với cấu hình 11 trường; nếu giữ 0,8079 thì cả bảng phải đổi sang họ A (mục 1.3).

### 4.3. Chương 4

**4.6. Thử nghiệm xử lý nhãn nhiễu.** Giữ đoạn mở, Bảng 4.9 và đoạn nhận xét về nhãn mềm. Thay đoạn cuối (đoạn Liu và Setiono) bằng:

"Thử nghiệm này xuất phát từ mức bất nhất của nhãn đo ở mục 3.3.6: trong các nhóm tin cùng nội dung ba trường chính, khoảng 43 % số tin trái nhãn đa số của nhóm. Nhãn mềm là cách duy nhất đề tài đã thử để mô hình học tỷ lệ ngành của nhóm thay vì một nhãn. Vì mức tăng không qua ngưỡng, mô hình chốt vẫn học với nhãn một ngành."

Mục 4.6 không còn định nghĩa IR hay nêu 0,8079 / 0,8133 / 0,7879. Các thử nghiệm SCE, GCE trong `artifacts/` không được viết thêm, vì chương hiện chỉ báo nhãn mềm (tác giả quyết định riêng nếu muốn đưa vào).

**4.8.1.** Đổi tên thành "Sai số trên train và khả năng tổng quát hóa". Viết lại ba đoạn đầu:

"Mục 2.4.2 dùng hai khoảng cách để chẩn đoán phần sai của mô hình. Khoảng từ trần accuracy thực nghiệm tới điểm trên train là chỉ báo gần đúng cho độ lệch. Khoảng từ train tới dev là chỉ báo cho khả năng tổng quát hóa [26]. Để có điểm trên train, đề tài chấm lại mô hình chốt trên 21.801 tin train, tại đúng hai checkpoint đã chọn theo dev.

Với bài toán ngành, accuracy trên train là 0,6805 và trên dev là 0,6775; khoảng train–dev chỉ 0,0029. Khoảng tới trần lớn hơn nhiều, dù chọn mốc nào: 0,1302 với trần ba trường (0,8107) và 0,2957 với trần đúng đầu vào 11 trường (0,9762) (mục 3.3.6). Theo macro-F1, khoảng train–dev là 0,0550. Như vậy phần sai của bài toán ngành nằm chủ yếu ngay trên train.

Hai khoảng cách này không bằng độ lệch và phương sai theo nghĩa lý thuyết. Trần được đo trên chính train và coi mọi tin không có bản trùng là đoán đúng được, nên khoảng tới trần chỉ là chỉ báo. Trần là giới hạn của accuracy; macro-F1 0,8133 của bộ đoán đa số chỉ là điểm tham chiếu cho Hình 4.3, không phải trần macro-F1."

Giữ đoạn lương, nhưng đổi "bị giới hạn chủ yếu bởi phương sai" thành "có dấu hiệu quá khớp: MAE trên dev gấp 3,3 lần trên train". Giữ các đoạn về epoch và độ dao động. Thêm một câu: "Mô hình chốt chỉ chạy một lần, nên các khoảng cách trên chưa có khoảng tin cậy theo seed." Câu tóm tắt cuối đổi thành "Tóm lại, phần sai của bài toán ngành nằm chủ yếu trên train, còn bài toán lương có dấu hiệu quá khớp."

Hình 4.3: chú thích đổi "mốc tham chiếu (train)" thành "macro-F1 của bộ đoán nhãn đa số theo ba trường (train), chỉ để tham chiếu". Không cần vẽ lại hình.

**4.10. Thảo luận.** Thay câu thứ hai bằng ba câu:

"Phần sai của bài toán ngành nằm chủ yếu ngay trên train, còn bài toán lương có dấu hiệu quá khớp (mục 4.8.1). Nhãn bất nhất giải thích được một phần lỗi: trên train, ít nhất 18,93 % số tin trái nhãn với một tin cùng nội dung ba trường chính (mục 3.3.6), nhưng mô hình còn cách trần ba trường 0,1302 trên chính train, nên nhãn không giải thích hết phần sai. Tám trường phụ làm hầu hết tin trở thành duy nhất mà không làm các nhóm còn so được nhất quán hơn; chưa có thực nghiệm bỏ từng nhóm trường để biết chúng giúp phân loại ngành tới đâu."

### 4.4. Chương 1

- 1.2: giữ đoạn "Thứ nhất". Thêm một câu cuối đoạn: "Mức độ của vấn đề này được đo ở mục 3.3.6." Không nêu công thức.
- 1.5: thay đoạn "Nhãn nhiễu và các ngành chồng lấn" (đang dùng 105 lỗi của mô hình chốt) bằng: "Nhãn nhiễu và các ngành chồng lấn: cùng một nội dung công việc có thể mang nhãn ngành khác nhau tùy người đăng, và nhiều ngành giáp ranh nhau về nội dung. Khi nhãn không nhất quán, một phần lỗi của mô hình đến từ dữ liệu chứ không từ mô hình, nên cần đo mức bất nhất này trước khi đọc kết quả."
- 1.6: thêm mục tiêu (6) là tùy chọn. Đề xuất KHÔNG thêm, để giữ trọng tâm. Nếu thêm: "(6) đo mức bất nhất của nhãn ngành theo các tập trường đầu vào." Khi đó Bảng 5.1 cần thêm một dòng.
- 1.9: đổi "nhãn không nhất quán đặt trần accuracy 0,8079 trên train (mục 4.6)" thành "trên train, ít nhất 18,93 % số tin trái nhãn với một tin cùng nội dung ba trường chính, nên bộ đoán chỉ đọc ba trường này không vượt accuracy 0,8107 (mục 3.3.6)".

### 4.5. Chương 5

- 5.1.1: thêm một câu, không hơn: "Đề tài cũng đo mức bất nhất của nhãn ngành: trong các nhóm tin cùng nội dung ba trường chính, khoảng 43 % số tin trái nhãn đa số của nhóm."
- 5.2.1, ý thứ ba: thay bằng "**Nhãn không nhất quán theo nội dung công việc.** Trên train, ít nhất 18,93 % số tin trái nhãn với một tin cùng tiêu đề, mô tả và yêu cầu, nên bộ đoán chỉ đọc ba trường này không vượt accuracy 0,8107. Với đủ 11 trường, trần là 0,9762, nhưng 94,35 % số tin không có bản trùng nên trần này gần như không ràng buộc. Mô hình chốt đạt 0,6805 trên train, nên ngoài nhãn còn phần sai do chính mô hình (mục 4.8.1)." Hai ý đầu của 5.2.1 (nhóm nghề khác, các ngành gần nhau) giữ nguyên; chúng là hai vấn đề riêng: ngành chồng lấn và giới hạn học của mô hình.
- 5.2.4: thêm "Đầu lương có dấu hiệu quá khớp" đã có; giữ.
- 5.3: thêm hai hướng, giữ đánh số liên tục: "Kiểm tra thủ công một mẫu các nhóm tin xung đột nhãn và đo mức đồng thuận giữa hai người gán nhãn (mục 5.2.1)." và "Bỏ lần lượt từng nhóm trường phụ khi huấn luyện để đo đóng góp của chúng cho bài toán ngành (mục 5.2.1)." Hướng "chạy nhiều seed" đã có (số 8).

## 5. Rà soát toàn báo cáo (Doc ngày 2026-12-21)

Không tìm thấy trên Doc: "80,79 %", "19,21 %", "Inconsistency Rate", "Bayes", "Human-level". Phần đầu (tóm tắt) không nêu 0,8079.

| Chỗ | Nội dung hiện tại | Vấn đề | Cơ sở | Đề xuất | Ưu tiên |
|---|---|---|---|---|---|
| 1.2 | Ví dụ 75 tin "kinh doanh bất động sản" | Đúng, giữ | — | Thêm trỏ sang 3.3.6 | Thấp |
| 1.5 | 105 lần nhầm của mô hình chốt | Dùng kết quả cuối để nêu thách thức | Thách thức phải có trước kết quả | Viết lại không dùng 105 | Trung bình |
| 1.9 | "nhãn không nhất quán đặt trần accuracy 0,8079 trên train (mục 4.6)" | Không nói phạm vi ba trường; trỏ mục sẽ đổi | Bảng 1.2, 1.3 | Câu ở 4.4 | Cao |
| 2.3.1 | "nhãn VietJobs được gán không nhất quán [13]" | Đúng, giữ | — | — | — |
| 2.4.2 | "mốc tham chiếu, tức điểm cao nhất mà nhãn hiện có cho phép (mục 4.6)" | Gọi trần là giới hạn tuyệt đối; khoảng tới trần = độ lệch | Trần đo trên train, không phải sai số Bayes [28] | Câu ở 4.1 | Cao |
| 2.4.3 | "trần do nhãn được đo ở mục 4.6" | Trỏ mục cũ | — | Trỏ 3.3.6 | Trung bình |
| 2.4 | Chưa có lý thuyết IR | Chương 4 dùng [24] mà Chương 2 không giải thích | — | Thêm 2.4.4 | Cao |
| 3.3 | Không có phép đo IR | Phép đo dữ liệu đặt ở Chương 4 | — | Thêm 3.3.6 | Cao |
| 4.6 đoạn cuối | Định nghĩa IR, 0,8079, 0,8133, 0,7879, "không mô hình nào như vậy..." | Lý thuyết và phép đo dữ liệu nằm trong mục thử nghiệm | — | Chuyển sang 2.4.4 và 3.3.6 | Cao |
| 4.8.1 đoạn 2 | "giới hạn chủ yếu bởi độ lệch", "thiếu 0,1275 so với trần 0,8079" | Dùng trần ba trường cho mô hình 11 trường; gọi khoảng là độ lệch | Bảng 1.6 | Viết lại như 4.3 | Cao |
| 4.8.1 đoạn 2 | "mô hình thiếu 0,1157 so với 0,8133" | Dùng macro-F1 bộ đoán đa số như trần | Macro-F1 đổi theo cách phá hòa (0,8133 / 0,7879) | Gọi là điểm tham chiếu | Cao |
| 4.8.1 đoạn 3 | "với mô hình chốt mốc chỉ là tham chiếu gần đúng" | Đúng hướng nhưng thiếu số 11 trường | Bảng 1.2 | Thay bằng số 0,9762 | Trung bình |
| 4.8.1 lương | "giới hạn chủ yếu bởi phương sai" | Đồng nhất khoảng train–dev với phương sai | — | "dấu hiệu quá khớp" | Trung bình |
| Hình 4.3 | "mốc tham chiếu (train)" | Có thể đọc là giới hạn tuyệt đối | — | Sửa chú thích | Trung bình |
| 4.8.2 | 507 nhóm, 1.034 tin trên chuỗi 11 cột | Đúng, khớp Exp4 họ M | — | Có thể trỏ thêm sang 3.3.6 | Thấp |
| 4.10 | "giới hạn chủ yếu bởi độ lệch ... phương sai" | Như 4.8.1 | — | Câu ở 4.3 | Cao |
| 5.2.1 ý 3 | "đây là mức cao nhất mà dữ liệu cho phép", "cách mốc này 0,1275" | Khẳng định quá bằng chứng | Bảng 1.2, 1.6 | Câu ở 4.5 | Cao |
| 5.3 mục 3 | "nhắm vào phần độ lệch của bài toán ngành" | Dùng "độ lệch" như đã chứng minh | — | "nhắm vào phần sai trên train của bài toán ngành" | Thấp |
| Tài liệu | [24], [25] đúng; [26] Ng | Thiếu tài liệu cho nhãn nhiễu và sai số Bayes nếu viết 2.4.4 | Mục 3 | Thêm [27], [28] | Trung bình |

## 6. Giữ, sửa, bỏ, chuyển

| Luận điểm | Quyết định | Đi đâu |
|---|---|---|
| Định nghĩa IR của Liu và Setiono | Chuyển | 4.6 → 2.4.4 |
| Bộ đoán nhãn đa số là cận trên [25] | Chuyển, viết thành chứng minh ngắn | 4.6 → 2.4.4 |
| Phép đo IR trên train | Chuyển và mở rộng thành năm cấu hình | 4.6 → 3.3.6 |
| 0,8079 | Giữ nếu dùng họ A; thay bằng 0,8107 nếu dùng họ M. Luôn ghi phạm vi ba trường | 3.3.6, 1.9, 5.2.1 |
| 0,8133 / 0,7879 | Giữ làm điểm tham chiếu cho Hình 4.3, không gọi là trần | 4.8.1 |
| "mức cao nhất mà dữ liệu cho phép" | Bỏ | 5.2.1 |
| "bị giới hạn chủ yếu bởi độ lệch / phương sai" | Sửa thành "phần sai nằm chủ yếu trên train" / "dấu hiệu quá khớp" | 4.8.1, 4.10 |
| 105 lỗi ở 1.5 | Bỏ khỏi 1.5, giữ ở 4.8.2 và 5.2.1 | 1.5 |
| Trần 11 trường 0,9762, độ phủ 5,65 %, IR có điều kiện | Thêm | 3.3.6, 4.8.1, 5.2.1 |
| Hai hướng phát triển mới | Thêm | 5.3 |

## 7. Phần chưa làm

- Chưa sửa repo hay Doc: chờ tác giả duyệt, theo Rule 15 và `quy-uoc-viet.md`.
- Notebook chưa được chạy: không có Jupyter trong `.venv` lẫn `.venv-dl`. `analysis.py` đã chạy và cho đúng các số trên.
- Exp5 dùng SentencePiece trực tiếp, không qua tokenizer Hugging Face, vì torch trong `.venv-dl` hỏng.
- Chưa tính khoảng tin cậy cho IR. Chưa có thực nghiệm bỏ từng nhóm trường phụ khi huấn luyện; mục 4.10 vì vậy không kết luận nhân quả.
- Ngày 2026-12-09 tác giả đã ghi vào danh sách không bao giờ ghi lại: "nhóm tin giống nhau trên 11 cột nhưng khác nhãn (507 nhóm / 1.034 tin)" ở Chương 3. Đề xuất 3.3.6 dùng lại đúng số này trong Bảng 3.x. Tác giả cần xác nhận yêu cầu mới thay quyết định cũ.
