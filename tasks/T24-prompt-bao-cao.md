# Prompt viết phần xử lý nhãn nhiễu vào báo cáo (Chương 2 lý thuyết, Chương 3 thực hiện)

Dán toàn bộ khối dưới đây cho người/mô hình viết. Mọi số trong khối đã đối chiếu với nguồn ngày
2026-12-03. Tài liệu tham khảo lấy từ `reports/Nhãn mâu thuẫn tin đăng lại.md`, chỉ giữ các mục đã
mở và đọc.

````text
Bạn viết hai phần của khóa luận tốt nghiệp (tiếng Việt) về phân loại ngành nghề từ tin
tuyển dụng tiếng Việt, chủ đề "xử lý nhãn nhiễu":
  A. Chương 2 (Cơ sở lý thuyết), mục 2.4 "Xử lý nhãn nhiễu" — chỉ lý thuyết.
  B. Chương 3 (thực hiện) — một mục "Xử lý nhãn nhiễu" kể những gì đề tài đã làm và đo được.

QUY TẮC VIẾT (bắt buộc)
1. Giọng tác giả: dùng "đề tài", câu trung tính. Không dùng "ta", "chúng ta", "chúng tôi".
2. Đơn giản, dễ hiểu, câu ngắn, mỗi câu một ý. Trình tự: vấn đề → ý tưởng → định nghĩa/công
   thức → đề tài dùng thế nào.
3. Không icon, không emoji, không ký hiệu đánh dấu việc cần làm trong văn bản.
4. Chỉ viết việc đã làm. Không "sẽ", "dự kiến", "đề xuất". Phương pháp xử lý chỉ có hai: nhãn
   mềm và điều chỉnh logit. Không nhắc SCE, GCE hay hàm mất mát chống nhiễu nào khác.
5. Chỉ dùng dữ liệu lược đồ v3 (bộ chia `splits-sal17-11c`). Không so với bộ chia nào khác.
6. Số theo kiểu Việt Nam: dấu phẩy thập phân, dấu chấm hàng nghìn (0,6296; 21.801).
7. Chỉ dùng các số cho dưới đây; không làm tròn khác, không thêm số nào khác.
8. Chỉ trích các tài liệu trong DANH MỤC TÀI LIỆU cuối khối. Không bịa trích dẫn. Chỗ cần tài
   liệu mà danh mục không có, ghi "[cần trích dẫn: <nội dung>]".
9. Không mô tả mã nguồn, tên hàm, tên tùy chọn dòng lệnh.
10. Thuật ngữ tiếng Anh ghi trong ngoặc ở lần đầu, sau đó dùng tiếng Việt.

==================================================================
PHẦN A — Chương 2, mục 2.4 "Xử lý nhãn nhiễu" (khoảng 1,5–2 trang)
==================================================================
Ý chính của cả mục: nhãn "nhiễu" không chỉ là nhãn sai. Khi các lớp chồng lấn về nghĩa, một mẫu
có thể có nhiều nhãn hợp lý. Mục này phân biệt hai trường hợp đó và trình bày hai phương pháp đề
tài đã thử. Không nêu số liệu của đề tài (số liệu nằm ở Chương 3).

2.4.1 Nhãn nhiễu và các loại nhiễu
- Định nghĩa: nhãn trong tập huấn luyện không phản ánh đúng lớp của mẫu.
- Phân loại của Frénay và Verleysen [1] theo cơ chế sinh nhiễu:
  NCAR — nhiễu hoàn toàn ngẫu nhiên, không phụ thuộc lớp hay nội dung mẫu;
  NAR — nhiễu phụ thuộc lớp thật (ví dụ lớp A hay bị gán nhầm thành lớp B);
  NNAR — nhiễu phụ thuộc cả lớp lẫn nội dung mẫu (còn gọi là nhiễu phụ thuộc mẫu,
  instance-dependent). Mẫu nằm gần ranh giới hai lớp dễ bị gán khác nhau hơn.
- Lưu ý: phân loại này giả định mỗi mẫu có đúng một lớp thật.

2.4.2 Biến thiên nhãn và chồng lấn ngữ nghĩa giữa các lớp
- Vấn đề: có những mẫu thuộc vùng chồng lấn giữa hai lớp, cả hai nhãn đều hợp lý. Gọi nhãn kia là
  "sai" là không đúng.
- Khái niệm biến thiên nhãn của con người (human label variation) [2]: sự khác nhau hợp lý giữa các
  lần gán nhãn, phân biệt với lỗi do sơ suất.
- Bất định ngẫu nhiên (aleatoric uncertainty) [3]: phần bất định không giảm được bằng mô hình tốt
  hơn, vì thông tin để phân biệt không có trong dữ liệu đầu vào. Phần này phụ thuộc vào đầu vào mà
  mô hình được đọc.
- Hệ quả 1, mức trần: nếu các mẫu có cùng đầu vào mang nhãn khác nhau, không mô hình nào đúng hết
  được. Dự đoán nhãn chiếm đa số trong nhóm mẫu cùng đầu vào là cách tốt nhất cho độ chính xác [3];
  điểm của cách này là một mức trần xấp xỉ (với macro-F1 nó không nhất thiết là cận trên chặt).
  Một câu dẫn về sai số Bayes ở mục 2.5.1, không định nghĩa lại.
- Hệ quả 2, mô hình phân vân: ở vùng chồng lấn, mô hình chia xác suất cho hai lớp; nhãn đúng
  thường là lựa chọn thứ hai.
- Bối cảnh lĩnh vực: mã hóa nghề nghiệp bằng tay vốn không nhất quán. Hai người mã hóa chỉ đồng ý
  khoảng 51 % ở mức chi tiết bốn chữ số và 77 % ở mức một chữ số [4]; ở mức chi tiết, các phép đo
  khác cho 35,7–66,5 % tùy hệ mã [5]. Nhóm tác giả bộ dữ liệu VietJobs cũng nêu các nhãn gốc của
  nền tảng chồng lấn ngữ nghĩa hoặc được gán không nhất quán, nên đã gộp lại thành 16 lĩnh vực [6].

2.4.3 Nhãn mềm (soft label)
- Vấn đề: nhãn one-hot buộc mô hình tin chắc 100 % vào một lớp, kể cả khi cùng nội dung có nhiều
  nhãn hợp lý.
- Ý tưởng: thay one-hot bằng phân bố nhãn. Với nhóm g các mẫu có cùng đầu vào:
      q_k = n_{g,k} / n_g
  n_{g,k} là số mẫu của nhóm mang nhãn k, n_g là số mẫu của nhóm. Mẫu đứng một mình hoặc nhóm chỉ
  có một nhãn giữ nguyên one-hot.
- Hàm mất mát: L = − Σ_k w_k · q_k · log p_k  (w_k là trọng số lớp ở mục 2.3).
- Nhãn gốc không đổi; chỉ mục tiêu của hàm mất mát đổi.
- Khác với làm mịn nhãn (2.3): làm mịn nhãn chia đều một phần nhỏ xác suất cho mọi lớp; nhãn mềm
  chia theo tần suất nhãn thật của nhóm.
- Bằng chứng trong tài liệu: huấn luyện bằng phân bố nhãn của người gán chủ yếu cải thiện độ hiệu
  chỉnh xác suất và entropy chéo, còn độ chính xác chỉ tăng ít [7][8].
- Một tính chất cần nêu: entropy chéo là quy tắc chấm điểm chuẩn (strictly proper scoring rule)
  [9], nên trên một nhóm mẫu cùng đầu vào, mô hình huấn luyện với nhãn cứng cũng hội tụ về phân bố
  nhãn của nhóm. Peterson và cộng sự [7] quan sát thấy huấn luyện bằng nhãn cứng lấy mẫu từ phân bố
  cho kết quả gần như bằng huấn luyện trực tiếp trên phân bố. Vì vậy khi dữ liệu đã chứa các bản lặp,
  nhãn mềm không đem thêm nhiều thông tin.

2.4.4 Điều chỉnh logit (logit adjustment) sau huấn luyện
- Vấn đề: khi lớp lệch, mô hình nghiêng về lớp lớn.
- Ý tưởng: trừ log tần suất lớp khỏi đầu ra trước khi chọn lớp, không cần huấn luyện lại:
      ŷ = argmax_k ( log p_k − τ · log π_k )
  π_k là tỷ lệ lớp k trong tập huấn luyện, τ là hệ số điều chỉnh (đề tài dùng τ = 1).
  [cần trích dẫn: logit adjustment cho dữ liệu đuôi dài]
- Lưu ý: phương pháp nhắm tới sai số cân bằng giữa các lớp; nếu mô hình đã được huấn luyện với trọng
  số lớp thì tần suất lớp có thể bị bù hai lần.

Kết mục: một câu nói hai phương pháp được áp dụng và đánh giá ở Chương 3. Không nêu số.

==================================================================
PHẦN B — Chương 3, mục "Xử lý nhãn nhiễu" (khoảng 2–2,5 trang, 3 bảng)
==================================================================
Bối cảnh (đã trình bày ở các mục trước của Chương 3, chỉ nhắc lại khi cần): lược đồ v3 gồm 30.279
tin có công bố lương, chia train / dev / test = 21.801 / 2.422 / 6.056 tin; 16 lớp ngành nghề.
Mô hình phân lớp đọc ba trường: tiêu đề, mô tả công việc, yêu cầu.

B1. Nhãn nhiễu trong dữ liệu: hiện tượng
- Loại 5.220 tin trùng hoàn toàn 17 cột đầu vào nhưng khác nhãn, trước khi chia tập. Sau bước này
  v3 không còn hai tin nào trùng cả 17 cột mà khác nhãn.
- Nhưng tính theo ba trường mô hình đọc, các tin đăng lại vẫn còn mâu thuẫn: các bản chỉ khác nhau ở
  những trường mô hình không đọc (phúc lợi, danh sách kỹ năng), có khi chỉ khác một dấu cách. Trên
  train có 3.665 nhóm cùng văn bản ba trường mang nhiều hơn một nhãn, gồm 8.316 tin.
- Ba ví dụ thật trên train (mỗi nhóm 3 tin, cùng văn bản ba trường, cùng địa điểm, kinh nghiệm,
  loại hợp đồng):
  (1) "2D Designer (UX/UI)" — thiết kế website, UI/UX, phối hợp team Marketing và Dev; yêu cầu Figma,
      Photoshop. Ba nhãn: marketing; công nghệ thông tin; thiết kế. Ba tin chỉ khác ở mục phúc lợi.
  (2) "Chuyên Viên Dưỡng Sinh, Chăm Sóc Da Chuyên Sâu" — chăm sóc da, tư vấn, báo giá dịch vụ. Ba
      nhãn: du lịch – dịch vụ; kinh doanh – chăm sóc khách hàng; y tế.
  (3) "Chuyên Viên Phát Triển Kinh Doanh" — phát triển điểm bán F&B tại sân bay. Ba nhãn: du lịch;
      kinh doanh; sản xuất.
  Nêu rõ: mỗi nhãn đều hợp lý, nên đây là biến thiên nhãn trên vùng chồng lấn (mục 2.4.2), không
  phải nhãn sai ngẫu nhiên. Nguyên tắc tác giả đặt ra (26/11/2026): không gán lại nhãn, không thay
  đổi dữ liệu thêm; mọi cải thiện chỉ đến từ thuật toán, cách huấn luyện và kiến trúc.

B2. Mức trần do nhãn không nhất quán
- Cách đo: gom các tin train có cùng văn bản ba trường (sau tách từ); mỗi tin được dự đoán bằng nhãn
  đa số của nhóm; chấm trên chính các tin đó (21.801 tin, 16.410 nhóm).
- Kết quả: accuracy 0,8079; macro-F1 0,8133. Gọi là trần xấp xỉ (xem 2.4.2). Trần đo trên train; áp
  cho dev với giả định dev mang cùng mức nhiễu (cùng một phép chia ngẫu nhiên).
- Bảng 1 — năm cặp lớp có nhiều nhóm mâu thuẫn nhất trên train:
  | Cặp lớp | Số nhóm ba trường mang cả hai nhãn |
  |---|---|
  | du lịch – kinh doanh | 414 |
  | du lịch – sản xuất | 304 |
  | marketing – thiết kế | 294 |
  | sản xuất – kinh doanh | 281 |
  | thiết kế – xây dựng | 240 |

B3. Thử nghiệm hai phương pháp
- Thiết lập: CafeBERT đóng băng, 512 token, cắt đoạn, gộp bốn lớp cuối; đầu Dense; entropy chéo có
  trọng số lớp hiệu dụng (β = 0,999) và làm mịn nhãn 0,05; 5 hạt giống (42–46); huấn luyện trên
  cpu; chấm trên dev (2.422 tin). Cùng dữ liệu, cùng vectơ, cùng tập dev với mô hình chốt; chỉ khác
  phần thân (Dense thay cho RNN đa nhiệm).
- Ba cấu hình: (1) cơ sở, nhãn one-hot; (2) nhãn mềm theo nhóm ba trường, tính chỉ trên train;
  (3) điều chỉnh logit trên xác suất dev của năm mô hình cơ sở, τ = 1, π là tỷ lệ lớp trên train,
  không huấn luyện lại.
- Quy tắc đặt trước khi đọc kết quả: một phương pháp chỉ được giữ nếu macro-F1 trung bình trên dev
  cao hơn cơ sở ít nhất 0,01.
- Bảng 2:
  | Cấu hình | macro-F1 (trung bình ± độ lệch chuẩn, 5 hạt giống) | Chênh so với cơ sở | Số hạt giống tốt hơn |
  |---|---|---|---|
  | Cơ sở | 0,6296 ± 0,0023 | — | — |
  | Nhãn mềm | 0,6300 ± 0,0029 | +0,0004 ± 0,0017 | 4/5 |
  | Điều chỉnh logit (τ = 1) | 0,4532 ± 0,0015 | −0,1764 ± 0,0013 | 0/5 |
  Số phụ nếu cần: macro-F1 bỏ lớp "nhóm nghề khác" 0,6641 (cơ sở), 0,6642 (nhãn mềm); accuracy
  0,6634 và 0,6663.
- Nhận xét:
  Nhãn mềm trung tính (+0,0004, trong dao động giữa các hạt giống). Đúng với tính chất ở 2.4.3: các
  bản lặp trong train đã đẩy mô hình về phân bố nhãn của nhóm, nhãn mềm chỉ nói ra điều đó trước.
  Điều chỉnh logit giảm mạnh vì mô hình đã có trọng số lớp, tần suất lớp bị bù hai lần.
  Không phương pháp nào đạt ngưỡng nên mô hình chốt (RNN đa nhiệm trên CafeBERT) giữ hàm mất mát cơ
  sở. Hai phương pháp không chạy lại trên mô hình chốt vì quy tắc chỉ đưa lên các phương pháp đã vượt
  ngưỡng trên đầu Dense.

B4. Lỗi của mô hình chốt: nhãn mâu thuẫn hay chồng lấn ngữ nghĩa
- Mục đích: kiểm tra lỗi trên dev đến từ đâu. Mô hình chốt sai 781 / 2.422 tin dev (một hạt giống).
- Bảng 3 — độ tự tin khi đúng và khi sai:
  | Nhóm tin dev | Số tin | Xác suất lớp chọn (trung bình) | Chênh lớp 1 và lớp 2 (trung vị) | Nhãn đúng là lựa chọn thứ hai |
  |---|---|---|---|---|
  | Dự đoán đúng | 1.641 | 0,662 | 0,551 | — |
  | Sai trong năm cặp lớp của Bảng 1 | 275 | 0,491 | 0,209 | 66,5 % |
  | Sai ở cặp lớp khác | 506 | 0,533 | 0,272 | 57,3 % |
  Đọc: khi sai, mô hình phân vân giữa hai lớp gần nghĩa, đúng hệ quả 2 ở 2.4.2. Lưu ý: khi đúng, xác
  suất trung bình cũng chỉ 0,662, nên chênh nhỏ là dấu hiệu, chưa phải bằng chứng đủ.
- Văn bản train gần nhất với mỗi tin dev, đo bằng độ tương đồng cosine TF-IDF trên ba trường (đo độ
  trùng từ, không đo nghĩa):
  tin dev có văn bản train gần như y hệt (cosine ≥ 0,9): 318 tin, tỷ lệ sai 0,519; văn bản train đó
  chỉ mang đúng nhãn trong 30,2 % trường hợp;
  cosine 0,8–0,9: 112 tin, tỷ lệ sai 0,491;
  cosine dưới 0,8: tỷ lệ sai 0,241–0,286.
  125 lỗi lấy đúng nhãn của văn bản train gần như y hệt; 616 / 781 lỗi không có văn bản train gần như
  y hệt nào.
- Kết luận B4: lỗi đến từ hai nguồn. Nguồn nhỏ hơn là tin đăng lại gần như y hệt mang nhãn khác (tỷ
  lệ sai gần gấp đôi). Nguồn lớn hơn là các văn bản khác nhau nhưng thuộc vùng chồng lấn ngữ nghĩa
  giữa các lớp. Cả hai là biến thiên nhãn trên vùng chồng lấn, không phải nhãn sai ngẫu nhiên, nên
  đổi hàm mất mát không tách được.
- Hạn chế (nêu ngắn): TF-IDF không đo nghĩa; một hạt giống; dev nhỏ; trần đo trên train; kết luận về
  nhãn mềm và điều chỉnh logit rút ra trên đầu Dense.

Nguồn số liệu (để tác giả ghi chú, không chép vào văn bản):
- 5.220 tin loại: scripts/build_sal17_split.py, build_meta.json (T23).
- Nhóm ba trường, trần, năm cặp lớp: tasks/T24-tran-nhan-11c.md; artifacts/eda/t24-ceiling.json.
- Bảng 2: artifacts/dl-cat-cafebert-dense-sal17chunk-t24{base,soft}-s42..46/metrics.json;
  artifacts/eda/t24-logit-adjust.json; các dòng *-t24* trong docs/04-results.md.
- Bảng 3 và B4: artifacts/eda/t24-semantic.json (scripts/t24_semantic_check.py).

DANH MỤC TÀI LIỆU (chỉ trích các mục này, đúng số thứ tự; tác giả sẽ đánh lại số theo danh mục
chung của khóa luận)
[1] B. Frénay, M. Verleysen. Classification in the Presence of Label Noise: A Survey. IEEE
    Transactions on Neural Networks and Learning Systems 25(5):845–869, 2014.
    doi:10.1109/TNNLS.2013.2292894
[2] B. Plank. The "Problem" of Human Label Variation: On Ground Truth in Data, Modeling and
    Evaluation. EMNLP 2022, 10671–10682. doi:10.18653/v1/2022.emnlp-main.731
[3] E. Hüllermeier, W. Waegeman. Aleatoric and epistemic uncertainty in machine learning: an
    introduction to concepts and methods. Machine Learning 110(3):457–506, 2021.
    doi:10.1007/s10994-021-05946-3
[4] W. Wan, C. B. Ge, M. C. Friesen và cộng sự. Automated Coding of Job Descriptions From a General
    Population Study: Overview of Existing Tools, Their Application and Comparison. Annals of Work
    Exposures and Health 67(5):663–672, 2023. doi:10.1093/annweh/wxad002
[5] T. Rémen, L. Richardson, C. Pilorget, G. Palmer, J. Siemiatycki, J. Lavoué. Development of a
    Coding and Crosswalk Tool for Occupations and Industries. Annals of Work Exposures and Health
    62(7):796–807, 2018. doi:10.1093/annweh/wxy052
[6] H. Pham Dinh, H. Nguyen Huy, M. El-Haj. VietJobs: A Vietnamese Job Advertisement Dataset.
    LREC 2026. arXiv:2603.05262
[7] J. C. Peterson, R. M. Battleday, T. L. Griffiths, O. Russakovsky. Human Uncertainty Makes
    Classification More Robust. ICCV 2019, 9616–9625. doi:10.1109/ICCV.2019.00971
[8] A. Uma, T. Fornaciari, D. Hovy, S. Paun, B. Plank, M. Poesio. A Case for Soft Loss Functions.
    HCOMP 2020, 8(1):173–177. doi:10.1609/hcomp.v8i1.7478
[9] T. Gneiting, A. E. Raftery. Strictly Proper Scoring Rules, Prediction, and Estimation. Journal
    of the American Statistical Association 102(477):359–378, 2007. doi:10.1198/016214506000001437

ĐẦU RA: văn bản hoàn chỉnh cho 2.4 và cho mục ở Chương 3, có tiêu đề mục con, ba bảng có tên bảng
và một câu dẫn trước mỗi bảng. Cuối cùng liệt kê riêng các chỗ "[cần trích dẫn]".
````
