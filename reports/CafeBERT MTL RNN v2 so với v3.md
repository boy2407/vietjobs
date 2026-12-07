# Hai lần chạy chưa chứng minh làm sạch có ích

Hai lần chạy CafeBERT MTL RNN (hidden 256) trên dữ liệu v2 và v3 **chưa cho phép kết luận rằng làm sạch dữ liệu giúp mô hình tốt hơn**. Trên tập `test`, hai con số gần như bằng nhau (macro-F1 0,6278 trên v2 và 0,6262 trên v3), nhưng hai tập `test` là hai tập hàng khác nhau, lấy từ hai quần thể khác nhau, nên không so trực tiếp được. Trên tập ngoài ext37k, tập chung duy nhất, v3 phân loại nhỉnh hơn (macro-F1 strict 0,6291 so với 0,6090), nhưng khi ghép cặp trên cùng các hàng thì khác biệt không có ý nghĩa thống kê. Về lương, v3 lại dự đoán **kém hơn rõ rệt** trên ext (MAE 5,994 so với 5,215 triệu, R² log 0,093 so với 0,380), và khác biệt này có ý nghĩa thống kê. Điều quan trọng nhất: hai lần chạy **không chỉ khác nhau về dữ liệu**. Lần chạy v3 còn đọc **11 cột** văn bản thay vì 3 cột, và **chia đoạn (chunking)** văn bản dài thay vì cắt ở 512 token. Bằng chứng trong repo cho thấy chính việc lệch đầu vào 11 cột so với 3 cột, chứ không phải việc làm sạch, mới là nguyên nhân chính khiến lương trên ext tụt. Muốn tách riêng tác động của làm sạch, cần một thiết kế thí nghiệm mới, được mô tả ở cuối báo cáo.

## Hai lần chạy khác nhau ở ba điểm, không phải một

Hai lần chạy được so là `dl-mtl-caf-rnn-b01-cw-s42-v2` (gọi tắt **R2**, split v2, `data/processed/splits`) và `dl-mtl-cafebert-rnn-sal17chunk-h256-s42` (gọi tắt **R3**, split v3, `data/processed/splits-sal17-11c`). Lưu ý cái bẫy tên gọi: hậu tố `-v2` trong tên R2 là phiên bản hàm mất mát T17, không phải "dữ liệu v2" ([tasks/T31-so-sanh-v2-v3.md](../tasks/T31-so-sanh-v2-v3.md)). Đây là cặp duy nhất cùng hidden 256, conv 64, `last4` và trọng số lớp `effective`. **Toàn bộ 22 siêu tham số huấn luyện trùng nhau**: lr 0,0003, 80 epoch, patience 12, batch 256, `max_len` 512, `label_smoothing` 0,05, `alpha_sal` 5,0, `beta_sal` 0,1, dropout 0,3, seed 42, cuda ([R2 config.json](../artifacts/dl-mtl-caf-rnn-b01-cw-s42-v2/config.json), [R3 config.json](../artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/config.json)).

Giả định "hai lần chạy chỉ khác dữ liệu" là sai. Ngoài tập hàng, còn hai khác biệt về đầu vào. Thứ nhất, R3 có `chunked: true`: tin dài hơn 512 token được chia thành các đoạn 512 rồi nối lại thành một chuỗi, không giới hạn độ dài; R2 cắt cứng ở 512 ([tasks/T23-train-lai.md](../tasks/T23-train-lai.md), dòng T23.5c và T23.7). Thứ hai, split v3 nối **8 trường có nhãn bổ sung** vào cuối cột `requirements_masked`, nên mô hình đọc **11 trường** thay vì 3 ([tasks/T23-split-sal17.md](../tasks/T23-split-sal17.md), nhật ký 2026-11-24; AGENTS.md Rule 5 mục 7). Hệ quả là trung vị số từ của đầu vào lương tăng từ 201 (v2) lên 315 (v3) ([tasks/T31-so-sanh-v2-v3.md](../tasks/T31-so-sanh-v2-v3.md) §3). Dòng của R3 trong `04-results.md` vẫn ghi `title+desc+req` (dòng 1014), vì các trường thêm nằm bên trong cột `req`; nhãn này đúng về mặt chữ nhưng dễ gây hiểu lầm.

Còn hai yếu tố gây nhiễu nhỏ hơn. R3 chạy hết 80 epoch (`best_epoch_sal` 78, MAE vẫn đang giảm), còn R2 dừng sớm ở epoch 42 (`best_epoch_sal` 30), nên đầu lương của R3 được huấn luyện lâu hơn. Phiên bản thư viện và GPU cũng khác: R2 dùng torch 2.14.0, RTX 4090; R3 dùng torch 2.14.1, RTX 5080, có cờ `resume: true` mà không có ghi chép nào về lý do ([R2 metrics.json](../artifacts/dl-mtl-caf-rnn-b01-cw-s42-v2/metrics.json), [R3 metrics.json](../artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/metrics.json)). Tóm lại, "v2 so với v3" thực chất là **"dữ liệu v2, 3 trường, cắt ở 512" so với "dữ liệu v3, 11 trường, chia đoạn"**.

| Yếu tố | R2 | R3 |
|---|---|---|
| Tập hàng | v2: 34.354 / 3.812 / 9.541 | v3: 21.801 / 2.422 / 6.056 |
| Trường văn bản đầu vào | 3 | 11 (8 trường nối vào `requirements_masked`) |
| Văn bản dài | cắt ở 512 token | chia đoạn 512, nối lại, không giới hạn |
| Số epoch thực chạy | 42 (dừng sớm) | 80 (chạm trần) |
| Môi trường | torch 2.14.0, RTX 4090 | torch 2.14.1, RTX 5080, `resume: true` |

## Trên tập test, 0,6278 và 0,6262 là hai thước đo khác nhau

Số liệu `test` của hai lần chạy, lấy từ `metrics_test.json`, nằm sát nhau ở phân loại và chênh lệch nhẹ ở lương:

| Chỉ số trên `test` | R2 (v2) | R3 (v3) |
|---|---|---|
| n phân loại | 9.541 | 6.056 |
| macro-F1 | 0,6278 | 0,6262 |
| macro-F1 không lớp rác | 0,6636 | 0,6653 |
| accuracy | 0,6682 | 0,6684 |
| n lương | 6.773 | 6.056 |
| MAE (triệu) | 3,923 | 3,847 |
| RMSE (triệu) | 10,023 | 10,911 |
| R² log | 0,603 | 0,642 |
| R² thang gốc | 0,329 | 0,323 |
| trong ±20 % | 57,7 % | 60,3 % |

Nguồn: [R2 metrics_test.json](../artifacts/dl-mtl-caf-rnn-b01-cw-s42-v2/metrics_test.json), [R3 metrics_test.json](../artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/metrics_test.json). Con số của R3 được gắn nhãn test-informed trong [docs/04-results.md](../docs/04-results.md) dòng 1016. R2 **không có dòng `-test` hay `-ext37k`** trong `04-results.md` và trong workbook; nguồn duy nhất là các file JSON.

Bảng này không trả lời được câu hỏi "v3 có tốt hơn không", vì hai tập `test` khác nhau từ gốc. Cả hai bộ lọc của v3 (bỏ 5.220 hàng có nhãn mâu thuẫn trên 17 cột, rồi chỉ giữ hàng có công bố lương) đều chạy trên toàn bộ 47.707 hàng **trước khi chia**, nên `test` v3 sạch hơn theo cấu tạo ([scripts/build_sal17_split.py](../scripts/build_sal17_split.py) dòng 24–33). Bộ lọc còn xóa **toàn bộ** thành viên của một nhóm mâu thuẫn, không chỉ nhãn thiểu số. `test` v2 có 29 % hàng không có lương, còn `test` v3 có lương ở 100 % hàng. `test` v3 cũng gần như không có tin đăng lại: chỉ 186 hàng nằm trong nhóm nhiều hàng, 1,02 hàng mỗi nhóm ([artifacts/eda/ch3-v3.json](../artifacts/eda/ch3-v3.json)).

Chính R2 cho thấy những hàng khó kéo điểm xuống mạnh thế nào. Trên `test` v2, phần "sạch" (8.452 hàng, không có bản gần trùng ≥ 90 % trong `train`) đạt macro-F1 **0,6488**, còn phần gần trùng (1.089 hàng) chỉ đạt **0,4511**; chỉ 30,6 % cặp gần trùng giữa `test` và `train` có cùng nhãn ([metrics_test_clean.json](../artifacts/dl-mtl-caf-rnn-b01-cw-s42-v2/metrics_test_clean.json); [tasks/T21-trung-gan-test-train.md](../tasks/T21-trung-gan-test-train.md)). Nghĩa là chỉ cần bỏ hàng khó khỏi `test`, điểm đã tăng khoảng 0,02 mà mô hình không đổi gì. Chưa có phép đo tương đương cho v3, nên không ghép được hai lát "sạch" với nhau.

Tài liệu nghiên cứu nói rõ điều này. Northcutt và cộng sự cho thấy sửa nhãn sai trong tập kiểm tra làm thay đổi chính thước đo, và khoảng chênh giữa điểm "gốc" và điểm "đã sửa" tăng theo tỉ lệ nhiễu ([arXiv 2103.14749](https://arxiv.org/abs/2103.14749)). Allamanis gọi việc so hai mô hình, mỗi mô hình chấm trên tập kiểm tra riêng của nó, là **"technically incorrect"** để đo tác động của làm sạch, vì không có cách tách khả năng học từ nhiều dữ liệu hơn khỏi tác động của việc làm sạch ([arXiv 1812.06469](https://arxiv.org/abs/1812.06469)). Các kiểm định ghép cặp như McNemar hay bootstrap ghép cặp đều giả định hai hệ thống được chấm trên **cùng** một tập hàng ([Dror và cộng sự, ACL 2018](https://aclanthology.org/P18-1128.pdf)), nên với hai tập `test` khác nhau, không kiểm định nào áp dụng được.

Cũng không thể chấm chéo (R3 trên `test` v2 hoặc ngược lại). Hai bộ dữ liệu được chia lại trên hai danh sách nhóm khác nhau, và có 23.578 `group_id` xuất hiện ở cả hai, nên một tin có thể nằm trong `train` bên này và `test` bên kia ([tasks/T31-so-sanh-v2-v3.md](../tasks/T31-so-sanh-v2-v3.md) §4). Số lượng cụ thể chưa được đếm.

## Trên ext37k, phân loại hòa còn lương tụt vì lệch đầu vào

ext37k là thước đo chung duy nhất: cùng file `data/external/vietjobs37k/ext37k-sal.csv`, cùng bảng ánh xạ 60 → 16, cùng 3 cột masked, và không lần chạy nào huấn luyện trên nó. Khung dữ liệu hai bên lệch nhau rất ít: bước khử trùng lặp so với corpus của chính lần chạy đó bỏ 50 hàng ở v2 và 47 hàng ở v3, nên R3 có thêm 3 hàng (6.114 so với 6.111; strict 2.814 so với 2.812). Chấm lại R3 trên đúng 2.812 hàng của R2 cho macro-F1 0,6289 và MAE 5,9948, gần như không đổi. Cần nhớ nhãn ext là nhãn "bạc" (silver): bảng ánh xạ 60 → 16 vẫn là bản nháp chưa duyệt, và nhãn lương có độ chính xác 97,0 % ([docs/10-danh-gia-ngoai.md](../docs/10-danh-gia-ngoai.md) §4.1).

| Chỉ số trên ext37k | R2 (v2) | R3 (v3) |
|---|---|---|
| macro-F1 strict (n) | 0,6090 (2.812) | 0,6291 (2.814) |
| accuracy strict | 0,6405 | 0,6606 |
| MAE, triệu (n) | 5,215 (6.111) | 5,994 (6.114) |
| RMSE, triệu | 8,823 | 9,797 |
| R² log | 0,380 | 0,093 |
| trong ±20 % | 45,9 % | 38,2 % |
| Spearman ρ | 0,668 | 0,646 |

Nguồn: [R2 external_37k/metrics.json](../artifacts/dl-mtl-caf-rnn-b01-cw-s42-v2/external_37k/metrics.json), [R3 external_37k/metrics.json](../artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/external_37k/metrics.json), `docs/04-results.md` dòng 1015.

**Phân loại: không phát hiện được khác biệt.** R2 chỉ lưu dự đoán từng hàng cho một mẫu 1.000 hàng strict (`external_37k/sample1k/predictions.parquet`), nên chỉ ghép cặp được trên mẫu đó. Có hai cách ghép đã được thực hiện độc lập. Cách thứ nhất dựng lại thứ tự khung ext của v3 để lấy `id` cho file dự đoán của R3 và ghép đủ 1.000 hàng: macro-F1 0,6129 (R2) so với 0,6331 (R3); số cặp bất đồng là 53 (R2 đúng, R3 sai) và 70 (R2 sai, R3 đúng). Kiểm định McNemar chính xác hai phía trên 53 và 70 cho **p ≈ 0,149**, không có ý nghĩa ở mức 0,05. Cách thứ hai tránh đọc lại `test.csv` nên chỉ ghép được 600 hàng: accuracy 0,6483 so với 0,6533, McNemar p = 0,815, chênh lệch macro-F1 +0,0077 với khoảng tin cậy 95 % là [−0,0350; +0,0478]. Cả hai cách đều cho cùng kết luận. Thêm nữa, khoảng chênh 0,020 trên toàn ext nhỏ hơn nhiều so với độ rộng bootstrap ở n = 2.814 (0,054).

**Lương: v3 kém hơn có ý nghĩa thống kê.** Trên 600 hàng ghép cặp, MAE là 5,680 (R2) so với 6,487 (R3), chênh +0,807 triệu với khoảng tin cậy [0,495; 1,109]. Trên 1.000 hàng, MAE là 5,571 so với 6,360. Tuy nhiên, khoảng chênh này **không thể quy cho làm sạch**. ext37k chỉ có 3 cột văn bản, trong khi R3 được huấn luyện với 11 cột, nên lúc chấm ext R3 đọc một dạng đầu vào nó chưa từng thấy. Nhật ký T30 cho thấy khi bỏ 8 trường thêm khỏi `dev` v3, cùng mô hình R3 có MAE tăng từ 3,480 lên **5,046**, R² log giảm từ 0,667 xuống **0,234**, macro-F1 giảm từ 0,6425 xuống 0,6234 ([tasks/T30-mtl-rnn-h256.md](../tasks/T30-mtl-rnn-h256.md), nhật ký 2026-12-02; `logs/t30-dev3cot-h256.txt`). Thí nghiệm này tái tạo phần lớn mức tụt lương trên ext. R3 trên ext cũng lệch có hệ thống: sai số trung bình −4,417 triệu, tỉ lệ trung vị dự đoán/thực tế 0,799, tức là đoán thấp. Tác giả ghi trong docs/10 §4.1 rằng nguyên nhân "chưa được kiểm", nên đây là manh mối mạnh, chưa phải kết luận đã chứng minh.

Ở cấp từng lớp, trên mẫu ghép cặp 1.000 hàng, R3 tăng mạnh ở kỹ thuật điện (+0,216), nhóm nghề khác (+0,190) và xây dựng (+0,090), nhưng giảm ở ngôn ngữ (−0,111), y tế (−0,111) và giáo dục (−0,089). Các lớp này chỉ có 5–186 hàng trong mẫu, nên từng biến động riêng lẻ là nhiễu và không nên diễn giải.

## Một seed duy nhất không đủ để tách tín hiệu khỏi nhiễu

Cả hai lần chạy chỉ dùng **seed 42**, và chưa có kết quả nhiều seed cho MTL RNN trên phiên bản nào. Các họ mô hình gần nhất cho thấy biên độ nhiễu do seed. MTL Dense CafeBERT trên v3 qua 5 seed (42–46) có macro-F1 ext strict từ 0,5177 đến 0,5919, **biên độ 0,074**; trên `dev` biên độ là 0,0079, trên `test` là 0,0130 (các dòng `dl-mtl-cafebert-dense-sal17chunk-s42..s46` trong [docs/04-results.md](../docs/04-results.md)). Trên v2, RNN CafeBERT đơn nhiệm qua 3 seed có biên độ macro-F1 `dev` 0,0163. Biên độ seed trên ext (0,074) còn lớn hơn độ rộng bootstrap (0,054), nên **phương sai do seed là nguồn nhiễu chính** trên ext. Khoảng chênh 0,020 giữa R2 và R3 nằm gọn trong đó. Khoảng chênh trên `test` (0,0016) còn nhỏ hơn mọi biên độ seed kể trên.

Tài liệu nghiên cứu cũng ủng hộ cảnh báo này. Reimers và Gurevych đo được rằng chỉ riêng seed đã làm hai hệ NER lệch nhau 1 điểm F1, đủ để một hệ trông "hiện đại nhất" hoặc "tầm thường", và khuyến nghị so phân phối điểm qua nhiều lần chạy ([EMNLP 2017](https://aclanthology.org/D17-1035.pdf)). Dodge và cộng sự tinh chỉnh BERT hàng trăm lần chỉ đổi seed và thấy điểm dao động đủ lớn để làm sai lệch so sánh giữa các mô hình ([arXiv 2002.06305](https://arxiv.org/abs/2002.06305)). Dietterich khuyến nghị McNemar khi mỗi thuật toán chỉ chạy được một lần, và 5x2cv khi chạy được nhiều lần vì nó đo được biến thiên do tập huấn luyện ([preprint](https://sci2s.ugr.es/keel/pdf/algorithm/articulo/dietterich1998.pdf)).

## Thiết kế thí nghiệm để tách riêng tác động của làm sạch

Nguyên tắc chung từ tài liệu là: huấn luyện mỗi biến thể trên tập `train` riêng, nhưng **chấm tất cả trên cùng một tập hàng cố định**, giữ nguyên mọi yếu tố khác, và lặp nhiều seed ([Allamanis 2019](https://arxiv.org/abs/1812.06469); [Lee và cộng sự, ACL 2022](https://arxiv.org/abs/2107.06499)). Northcutt và cộng sự thêm một đối chứng quan trọng: bỏ **cùng số lượng hàng ngẫu nhiên** để tách tác động của "bỏ hàng nào" khỏi "bỏ bao nhiêu hàng" ([arXiv 1911.00068](https://arxiv.org/abs/1911.00068)). Áp dụng vào dự án này, thiết kế đề xuất như sau.

**Giữ cố định đầu vào và kiến trúc.** Mọi biến thể dùng cùng CafeBERT MTL RNN h256, conv 64, cùng 22 siêu tham số, **cùng 3 cột** (`job_title_masked`, `description_masked`, `requirements_masked` không có 8 trường thêm), và **cùng chế độ xử lý văn bản dài** (hoặc cắt 512 cho tất cả, hoặc chia đoạn cho tất cả). Dùng 3 cột vì ext37k chỉ có 3 cột, nhờ đó loại được lỗi lệch đầu vào. Cố định số epoch hoặc cùng quy tắc dừng sớm, chạy trên cùng loại GPU và cùng phiên bản thư viện.

**Chỉ thay đổi tập huấn luyện, với bốn biến thể.** Biến thể A dùng `train` v2 đầy đủ. Biến thể B dùng `train` v2 sau khi bỏ hàng mâu thuẫn nhãn 17 cột, chỉ bỏ những hàng thuộc `train` v2, không chia lại; đây là "làm sạch". Biến thể C dùng `train` v2 bỏ **cùng số hàng như B nhưng chọn ngẫu nhiên**, phân tầng theo lớp; đây là đối chứng kích thước. Khi đó B − C ước lượng tác động của *việc bỏ đúng hàng nhiễu*, còn C − A ước lượng tác động của *việc mất dữ liệu*. Biến thể D tùy chọn: B cộng bộ lọc chỉ giữ hàng có lương, để tách riêng tác động của bộ lọc lương với đầu phân loại. Dùng chung `dev` v2 để dừng sớm và chọn mô hình.

**Một tập kiểm tra cố định cho mọi biến thể.** Vì không chia lại, cả bốn biến thể đều không đụng tới `test` v2 trong huấn luyện, nên có thể chấm cả bốn trên **đúng 9.541 hàng** đó mà không rò rỉ, đúng với Rule 5. Báo cáo kết quả theo hai thước đo trên cùng các hàng như Northcutt đề xuất: toàn bộ `test` v2 với nhãn gốc, và lát con không mâu thuẫn, có lương (những hàng sẽ sống sót qua bộ lọc v3). Thêm lát "sạch" và "gần trùng" của T21 để thấy biến thể nào học thuộc nhãn nhiễu. Việc chấm `test` phải đi qua `--confirm-test` và cần tác giả cho phép như một ngoại lệ mới, vì lần chấm R2 đã dùng `test` v2. Nếu không muốn đụng `test`, có thể dùng **ext37k làm tập chính** (ext không phải `test`, và đầu vào 3 cột khớp hoàn toàn) cộng với `dev` v2, chấp nhận nhãn bạc. Nên lưu dự đoán từng hàng kèm `id` và `job_title` cho mọi biến thể trên ext, vì `id` trong ext37k không duy nhất.

**Lặp seed và kiểm định ghép cặp.** Chạy mỗi biến thể **ít nhất 3, tốt nhất 5 seed** (42–46). Báo cáo trung bình ± độ lệch chuẩn. Với từng cặp seed, chạy McNemar chính xác cho accuracy và bootstrap ghép cặp (B = 10.000) cho macro-F1 và MAE trên cùng tập hàng. Chỉ kết luận "làm sạch có ích" khi B tốt hơn **cả** A **và** C một cách nhất quán qua các seed, và khoảng tin cậy ghép cặp không chứa 0. Với ext, ngưỡng tối thiểu nên lớn hơn biên độ seed đã đo (khoảng 0,07 macro-F1 cho họ Dense), hoặc dùng trung bình nhiều seed để thu hẹp nhiễu.

**Tách riêng hai yếu tố còn lại nếu cần.** Muốn biết 11 cột và chunking đóng góp bao nhiêu, chạy thêm hai thí nghiệm trên dữ liệu v3 với cùng seed: R3 với 3 cột (giữ chunking), và R3 với 3 cột và cắt 512. So với R3 hiện có trên `dev` v3 và ext, hai thí nghiệm này cho biết phần chênh lệch nào thuộc về đầu vào, không cần đụng tới `test`. Cách rẻ nhất để bắt đầu là chấm lại R2 trên toàn bộ ext với dự đoán từng hàng được lưu, từ `best.pt` và `best_sal.pt` sẵn có, để có kiểm định ghép cặp trên đủ 2.812 hàng thay vì mẫu 1.000.

## Kết luận

Câu trả lời trung thực là: **dữ liệu hiện có không ủng hộ, cũng không bác bỏ** giả thuyết "làm sạch giúp mô hình tốt hơn". Trên `test`, hai con số đo hai quần thể khác nhau, và R2 đã cho thấy chỉ riêng việc bỏ hàng khó cũng đủ nâng macro-F1 khoảng 0,02. Trên ext, phân loại hòa trong giới hạn nhiễu, còn lương thì tụt, nhưng bằng chứng chỉ về phía lệch đầu vào 11 cột so với 3 cột chứ không phải về phía làm sạch. Nếu viết vào luận văn câu "dữ liệu v3 làm mô hình tốt hơn", hội đồng có thể bác ngay bằng chính các file trong repo.

Phát hiện có giá trị thực tiễn nhất lại nằm ngoài câu hỏi ban đầu: **8 trường thêm giúp mô hình rất nhiều khi có mặt, nhưng làm nó gãy khi vắng mặt**. R² log trên `dev` v3 rơi từ 0,667 xuống 0,234 chỉ vì thiếu các trường đó. Mọi đánh giá bên ngoài hay mọi điểm suy luận thực tế không có đủ 11 trường sẽ gặp đúng vấn đề này, và đó là rủi ro cho T5.1 (điểm suy luận) theo Rule 4. Ngoài ra, `data/processed/splits-sal17-11c/manifest.json` vẫn ghi số hàng của split v2; số đúng của v3 nằm trong `splits-sal17/build_meta.json` và `artifacts/eda/ch3-v3.json`. Lỗi siêu dữ liệu này nên được sửa trước khi bất kỳ chương nào trích dẫn manifest đó.
