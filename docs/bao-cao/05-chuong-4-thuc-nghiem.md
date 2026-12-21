[← Chương 3](04-chuong-3-phuong-phap.md) · [Bảng điều khiển](00-index.md) · [Chương 5 →](06-chuong-5-he-thong.md)

# PHẦN NHÁP CHO CHƯƠNG 4 – CÀI ĐẶT THỬ NGHIỆM

> Các mục dưới đây được chuyển nguyên văn từ Chương 3 cũ ngày 2026-11-23, khi repo
> chuyển sang bố cục 6 chương của bản Doc. Số mục (§3.x) là số cũ, giữ lại để truy
> vết. Phần này **chưa được duyệt**; nó được viết lại khi tới lượt Chương 4.

---

## 3.1. Tổng quan quy trình thực hiện

![Sườn tổng thể hệ thống](../figures/01-suon-tong-the.png)

**Hình 3.1: Sơ đồ tổng quan quy trình thực hiện đề tài**

Quy trình gồm sáu khâu nối tiếp:

**Bảng 3.1: Sáu khâu của quy trình**

| Khâu | Việc làm | Mô-đun | Đầu ra |
|---|---|---|---|
| 1 | Làm sạch, loại trùng | `dataset.py` | 47.707 dòng |
| 2 | Xử lý tiếng Việt, tách từ | `vitext.py` | 9 cột đã tách từ |
| 3 | Chia tập theo nhóm | `dataset.py` | 34.354 / 3.812 / 9.541 |
| 4 | Phân tích khám phá | `scripts/analyze_data.py` | 11 hình + `summary.json` |
| 5 | Biểu diễn bằng PhoBERT | `dl/encode.py` | vectơ 768 chiều, lưu đệm |
| 6 | Huấn luyện phần dày đặc | `dl/train_dl.py` | mô hình + `metrics.json` |

Một quyết định kiến trúc bao trùm cả sáu khâu: **các khâu 1–3 chạy một lần và kết
quả được ghi xuống đĩa**, các khâu 5–6 đọc lại kết quả đó. Lý do là chi phí: riêng
việc tách từ cho 47.707 tin mất **780,3 giây** (13 phút), với **0 lỗi**. Nếu tách từ
nằm trong vòng lặp huấn luyện thì mỗi lần chạy phải trả lại đúng 13 phút đó.

## 3.3. Xử lý ngôn ngữ tiếng Việt

PhoBERT cắt văn bản thành **đơn vị con BPE** rồi tra trong bảng nhúng đã học từ một
kho văn bản đã chuẩn hoá và đã tách từ. Văn bản lệch khỏi phân bố đó không gây lỗi,
nó chỉ vỡ thành những mảnh hiếm và cho vectơ kém hơn. Vì vậy mọi bước dưới đây nhằm
đưa văn bản của đề tài về đúng dạng PhoBERT đã học.

Mô hình đọc đúng ba cột: `job_title`, `description`, `requirements_text` (bài lương
đọc bản `*_masked` của cùng ba cột, §3.4). Mỗi cột đi qua các bước sau, theo đúng thứ
tự trong mã nguồn (Hình 3.2, Bảng 3.6).

![Đường văn bản từ tin thô tới PhoBERT](../figures/03-xu-ly-tieng-viet.png)

**Hình 3.2: Các giai đoạn xử lý văn bản từ tin thô tới vectơ PhoBERT**

**Bảng 3.6: Các bước xử lý văn bản trước khi vào PhoBERT**

| # | Bước | Ví dụ | Nơi chạy |
|---|---|---|---|
| 1 | Chuẩn hoá Unicode NFC, bỏ ký tự điều khiển và dấu đầu dòng, gộp khoảng trắng | `e` + hai dấu tổ hợp → `ế` | `dataset.clean` → `vitext.preprocess` |
| 2 | Chuẩn hoá vị trí dấu thanh | `hòa` = `hoà` · `thúy` = `thuý` | như trên (`tone=True`) |
| 3 | Mở rộng từ viết tắt | `NV` → `nhân viên` · `BHXH` → `bảo hiểm xã hội` | như trên (`abbrev=True`) |
| 4 | Che con số lương — chỉ bản `*_masked` | `18 triệu` → `<SALARY>` | như trên (`mask=True`) |
| 5 | Tách từ (`underthesea`) | `nhân viên` → `nhân_viên` | `vitext.segment_many`, ra cột `*_seg` |
| 6 | Ghép ba trường, tiêu đề đứng trước | `tiêu đề . mô tả . yêu cầu` | `dl/text.py` |
| 7 | Tách đơn vị con BPE, cắt ở 256 token | — | `dl/encode.py` (tokenizer của `vinai/phobert-base-v2`) |

Thứ tự này là bắt buộc. Che lương chạy **sau** mở rộng viết tắt, vì `8tr` phải thành
một con số trước khi che được. Che lương chạy **trước** tách từ, vì `<SALARY>` không
được bị tách. Văn bản giữ nguyên chữ hoa, vì tokenizer của PhoBERT phân biệt hoa
thường. Cái giá của việc cắt ở 256 token được đo ở §3.6.8.

### 3.6.6. Mốc cơ sở không dùng mô hình — học trên `train`, chấm trên `dev`

Đây là mục duy nhất **không** đọc tệp gốc. Một mốc cơ sở là thứ mô hình phải vượt qua,
nên nó phải được đo ở đúng nơi mô hình được đo: học trên `train`, chấm trên `dev`,
không bao giờ chạm `test`.

> **Đo lại trên lược đồ chia v2** (`train` 34.354 / `dev` 3.812 / `test` 9.541),
> 12/09/2026.

**Bảng 3.16: Mốc cơ sở không dùng mô hình**

| Quy tắc dự đoán | Kết quả |
|---|---|
| Lương — đoán trung vị tập train (13,0) cho mọi tin | MAE **5,70** triệu · RMSE **10,52** triệu · R² −0,059 |
| Lương — **biết trước ngành nghề thật**, đoán trung vị ngành đó | MAE **5,57** triệu · RMSE **10,33** triệu · R² −0,022 |
| Ngành nghề — luôn đoán lớp lớn nhất | accuracy 0,2062 · macro-F1 **0,0214** |
| Công bố lương — luôn đoán "có" | accuracy **0,7078** |

## 3.7. Kiến trúc mô hình

![Kiến trúc học sâu](../figures/04-kien-truc-hoc-sau.png)

**Hình 3.11: Hai mạng riêng: PhoBERT đóng băng + khối kết nối đầy đủ + một nhánh đầu ra**

### 3.7.1. Luồng dữ liệu

```
tin tuyển dụng (tiêu đề · mô tả · yêu cầu, đã tách từ)
   → chọn họ cột: raw (phân loại) | masked (lương)
   → PhoBERT-base-v2, 135 triệu tham số, ĐÓNG BĂNG, cắt ở 256 token
   → gộp trung bình có mặt nạ → vectơ 768 chiều
   → lưu đệm .npy (tính một lần)
   → LayerNorm → 768→256 → GELU → dropout → 256→128 → GELU
   → mạng phân loại: 128 → 16 lớp   (cross-entropy)
   → mạng lương:     128 → 1        (Huber trên log1p)
```

Hai bài toán là **hai mạng riêng biệt**, mỗi mạng có khối dày đặc và bộ đệm vectơ
của mình (họ `raw` cho phân loại, họ `masked` cho lương).

### 3.7.2. Năm quyết định thiết kế và lý do đo được của từng quyết định

**Bảng 3.19: Năm quyết định kiến trúc**

| Quyết định | Lý do |
|---|---|
| **Đóng băng PhoBERT** | Vectơ tính một lần rồi lưu đệm; các lần huấn luyện phần dày đặc đọc lại vectơ đó thay vì chạy lại PhoBERT |
| **Đầu vào đã tách từ** | PhoBERT được tiền huấn luyện trên văn bản tách từ. Đưa văn bản chưa tách là đưa sai phân bố |
| **Gộp trung bình, không dùng vectơ `<s>`** | Khi không tinh chỉnh, vectơ `<s>` của PhoBERT chưa từng được huấn luyện cho nhiệm vụ nào; lấy trung bình các token giữ lại nhiều tín hiệu từ vựng hơn |
| **Lưu đệm vectơ ra `.npy`** | Trọng số đóng băng ⇒ vectơ không đổi giữa các epoch. Nhúng 34.354 tin `train` chỉ làm một lần (T1.2); mọi lần huấn luyện sau đọc lại tệp đệm |
| **Huber cho hồi quy, không dùng MSE** | Lương lệch phải nặng (độ lệch 11,90, max 500 triệu trên tệp gốc). MSE để một nhúm điểm ngoại lệ kéo toàn bộ gradient |

### 3.7.3. Chuẩn hoá đầu vào — quyết định cứu cả nhánh phân loại

Vectơ PhoBERT **dị hướng**: cosin giữa hai tin bất kỳ có trung vị **0,896**
(p05 = 0,838 · p95 = 0,943) — mọi tin nằm trong một hình nón hẹp. `LayerNorm` chuẩn
hoá **theo từng mẫu**, nên nó không gỡ bỏ được hướng chung đó.

Giải pháp gồm ba phần, áp cùng lúc:

1. Chuẩn hoá **theo từng chiều** bằng thống kê của tập `train`, lưu thành
   `scaler.npz` bên cạnh mô hình — vì đường suy luận bắt buộc phải dùng đúng những
   con số đó (Quy tắc 4: huấn luyện và suy luận dùng chung một đường mã).
2. Cắt chuẩn gradient ở **1,0**.
3. Giảm tốc độ học từ 1e-3 xuống **3e-4**.

Sự cố dẫn tới ba quyết định này, và cách chẩn đoán nó, được trình bày ở §4.6 — vì đó
là một kết quả thực nghiệm, không phải một lựa chọn thiết kế có sẵn.

---

### 3.7.4. Trunk dùng chung cho hai bài toán (T4.1)

Nguyên lý. Học đa nhiệm cho hai bài dùng chung một phần thân (trunk). Mỗi bài giữ một đầu ra riêng. Thân nhận gradient từ cả hai loss.

Áp dụng ở đây. Thân đọc họ `masked`, vì bài lương chỉ được đọc cột đã che (§3.4). Thân: LayerNorm → Linear 1024→256 → GELU → Dropout 0,3, trên vectơ CafeBERT 512 token đã gộp. Hai đầu, mỗi đầu Linear 256→128 → GELU → Dropout → Linear ra 16 lớp hoặc 1 giá trị `log1p` lương. Loss là `CE + α · SmoothL1`; phần lương chia cho số tin có lương trong batch, nên 28,5 % tin không có lương chỉ góp vào loss phân lớp.

Khác mặc định. α = 5 thay vì 1: ở α = 1, loss lương chỉ bằng 0,06 lần loss phân lớp, nên thân gần như chỉ học cho phân lớp. α được chọn bằng quét trên `dev` (§4.4.3).

> **Nguồn số liệu:** `artifacts/dl-mtl-cafe512-a1-s42/history.jsonl` (epoch 9), `artifacts/dl-mtl-cafe512-a{1,5,10,20}-s42/metrics.json`.

### 3.7.5. Nối hai encoder đông lạnh (T12.1)

Nguyên tắc. Hai encoder đông lạnh cho hai góc nhìn khác nhau về cùng một tin: PhoBERT (768 chiều, văn bản đã tách từ, 256 token) và CafeBERT (1024 chiều, văn bản chưa tách từ, 512 token). Thay vì chọn một, head dense nhận vectơ nối `[PhoBERT ‖ CafeBERT]` có 1792 chiều. **Áp dụng.** Tùy chọn `--concat-encoder cafebert --concat-max-len 512` của `train_dl.py`, chỉ dùng với `--head dense`, mặc định tắt. Không nhúng lại: hai cache `.npy` đã có được đọc trực tiếp. Chuẩn hoá theo từng chiều vẫn tính trên `train` như §3.7.3, nay trên 1792 chiều. **Ràng buộc thứ tự hàng.** Hai cache chỉ được ghép khi sidecar của cả hai cùng split, cùng họ cột và cùng số dòng với `split` (`encode.check_same_rows`); thứ tự hàng do `D.load_split` quyết định nên ba khoá này là bằng chứng. **Quy tắc 3.** Bài toán lương đọc họ `masked` cho cả hai encoder (`cafebert-{train,dev}-masked-len512.npy` và `train/dev-masked-len256.npy`); phân loại đọc họ `raw`. Hàm kiểm tra từ chối ghép khác họ. **Lý do chọn.** Đo bằng 5 seed, §4.4.4: nối giảm MAE lương so với mỗi encoder đơn ở cả 5 seed, phân loại tăng nhẹ macro-F1 (KTC sát 0).

> **Nguồn số liệu:** `src/vietjobs/dl/train_dl.py`, `src/vietjobs/dl/encode.py` (`check_same_rows`); `artifacts/t121/summary.json`; [06 §5.8](../06-baseline-dl.md).

## 3.8. Các độ đo đánh giá

### 3.8.1. Bài toán phân loại ngành nghề

Độ đo chính: macro-F1. Lớp lớn nhất gấp hơn 25 lần lớp nhỏ nhất, nên accuracy sẽ
vui vẻ che giấu một mô hình bỏ qua toàn bộ cái đuôi.

*Nguyên lý:* với mỗi lớp, tính precision và recall rồi lấy trung bình điều hoà thành
F1; macro-F1 là trung bình cộng **không trọng số** của 16 giá trị F1 đó. Không trọng
số nghĩa là lớp 322 tin có tiếng nói ngang lớp 8.213 tin.

Báo cáo kèm theo:

- `f1_macro_no_junk` — macro-F1 trên 15 lớp, bỏ `nhóm_nghề_khác`. Lớp này là ngăn
  chứa tạp; báo cáo cả hai con số giữ cho **nhiễu nhãn** và **lỗi mô hình** không bị
  trộn làm một.
- `f1_weighted` (ghi là **F1**) — cùng F1 nhưng trung bình có trọng số theo số mẫu
  mỗi lớp, và `accuracy`. Từ 2026-09-20 đây là toàn bộ bộ chỉ số của bài phân lớp:
  `balanced_accuracy` và `top3_accuracy` đã bị bỏ khỏi `evaluate.py`, nên các lần
  chạy từ ngày đó không còn ghi hai số này.
- Ma trận nhầm lẫn và 10 cặp lớp bị nhầm nhiều nhất.

### 3.8.2. Bài toán hồi quy mức lương

Mọi con số được **quy đổi về triệu VND/tháng** trước khi báo cáo. Một MAE trong không
gian logarit không phải con số ai hành động được.

**Bảng 3.20: Các độ đo của bài toán hồi quy**

| Độ đo | Ý nghĩa |
|---|---|
| MAE | Sai số tuyệt đối trung bình |
| RMSE | Căn bậc hai của sai số bình phương trung bình — phạt nặng các lỗi lớn |
| R² (log) | Hệ số xác định, tính trên thang `log1p` |
| ±20 % | Tỷ lệ tin có dự đoán nằm trong ±20 % giá trị thật |

### 3.8.3. Quy tắc quyết định khi so sánh hai mô hình

Ba ràng buộc bắt buộc với mọi bảng so sánh:

1. Mọi mô hình được thử cùng một số cấu hình. So "cái tốt nhất trong chín lần
   thử" với "lần thử đầu tiên" là so công sức tinh chỉnh, không phải so thuật toán.
2. Mỗi lần chạy đều lưu dự đoán từng dòng. Không có nó thì lần chạy đó **không
   ghép cặp được** với lần chạy nào khác.
3. Quyết định bằng bootstrap ghép cặp, không bằng độ lệch chuẩn. Dùng **một** ma
   trận chỉ số dùng chung cho mọi mô hình được so, rồi đọc `P(A > B)`. Ngưỡng:
   > 0,975 hoặc < 0,025 là khác biệt rõ; quanh 0,5 là không phân biệt được.

Độ lệch chuẩn theo từng mô hình vẫn được báo cáo nhưng **không dùng để ra quyết
định**: nó trả lời "điểm số này dịch chuyển bao nhiêu nếu đổi tập dev", trong khi câu
hỏi cần trả lời là "A có thắng B trên đúng những dòng đó không". Hai mô hình thường
sai trên cùng những tin mơ hồ, nên phép so ghép cặp nhạy hơn hẳn.

> **Nguồn số liệu:** [03-protocol.md](../03-protocol.md) §4 và §7 ·
> [05-phan-tich-du-lieu.md](../05-phan-tich-du-lieu.md) ·
> [06-baseline-dl.md](../06-baseline-dl.md) §2 và §5.4.

---

# CHƯƠNG 4. CÀI ĐẶT THỬ NGHIỆM VÀ KẾT QUẢ

> **Nguồn số liệu:**
> - Mô hình chốt: `artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/` (`config.json`, `metrics.json`, `metrics_test.json`, `external_37k/metrics.json`); nhật ký `logs/dl-mtl-cafebert-rnn-sal17chunk-h256-s42.txt`, `logs/t30-dev3cot-h256.txt`.
> - Đầu Dense, 5 lần chạy: `artifacts/dl-{cat,sal,mtl}-*-dense-sal17{,chunk}-s4{2..6}/metrics.json` (trung bình ± độ lệch chuẩn tính từ các tệp này).
> - Đầu RNN: `artifacts/dl-{cat,sal,mtl}-*-rnn-sal17chunk{,-h256}-s42/metrics.json`; các dòng tương ứng trong `docs/04-results.md`.
> - Trọng số khoảng lương: `artifacts/eda/salary-bin-weights-train-v3.json`. Mốc không mô hình: `artifacts/eda/floors-sal17-11c.json`. Dò tuyến tính: dòng `probe-cafebert-{cat,sal}-sal17chunk` trong `docs/04-results.md`.
> - Nhãn nhiễu: `artifacts/dl-cat-cafebert-dense-sal17chunk-t24{base,soft,sce,gce}-s4{2..6}/metrics.json`; quy tắc và quyết định: `tasks/T24-tran-nhan-11c.md`.
> - Phân tích lỗi: `artifacts/eda/loi-xung-dot-dev.json`, `artifacts/eda/xung-dot-11c.json`, `artifacts/eda/near_dup_dev_score-splits-sal17-11c.json`, `artifacts/eda/near_dup_test-splits-sal17-11c.json`, `artifacts/eda/mask-leak-impact-dev.json`.
> - VietJobs-37K: `docs/10-danh-gia-ngoai.md` §4.1. Môi trường: `metrics.json` (`env`, `seconds`), `vast/dot-30-t28-cham-test.md`, `tasks/T23-train-lai.md`, `tasks/T28-cham-test-vast.md`. Chọn mô hình: `docs/adr/0001-mo-hinh-chot.md`.

## 4.1. Độ đo đánh giá

Với bài toán phân loại, độ đo chính là F1 trung bình macro (macro-F1). Với mỗi lớp c, các tin của tập đánh giá được đếm thành ba loại:

- TP_c: số tin thuộc lớp c và được đoán đúng là c;
- FP_c: số tin không thuộc lớp c nhưng bị đoán là c;
- FN_c: số tin thuộc lớp c nhưng bị đoán sang lớp khác.

Từ ba số này, đề tài tính độ chính xác theo lớp P_c (precision), độ phủ R_c (recall) và F1_c:

![Công thức (4.1)](../figures/cong-thuc/4-1.png)
P_c cho biết trong các tin được đoán là c, bao nhiêu phần đoán đúng. R_c cho biết trong các tin thật sự thuộc c, mô hình tìm ra được bao nhiêu phần. F1_c là trung bình điều hòa của P_c và R_c, nên chỉ cao khi cả hai cùng cao. Macro-F1 là trung bình cộng của F1_c trên mọi lớp:

![Công thức (4.2)](../figures/cong-thuc/4-2.png)
trong đó K = 16 là số nhóm ngành nghề. Macro-F1 coi mọi lớp nặng như nhau, nên không bị các lớp lớn chi phối như tỷ lệ tin đoán đúng trên toàn tập (accuracy). Đề tài báo cáo thêm accuracy và macro-F1 bỏ nhóm nghề khác. Độ đo sau bỏ các tin thuộc lớp nhóm nghề khác rồi tính macro-F1 trên 15 lớp còn lại, vì lớp này không mô tả một ngành cụ thể.

Với bài toán lương, đề tài dùng các ký hiệu sau:

- n: số tin trong tập đánh giá;
- y_i: lương thật của tin thứ i, tính bằng triệu đồng/tháng;
- z_i = log(1 + y_i): lương thật của tin i trên thang log, với log là logarit tự nhiên;
- ẑ_i: giá trị mô hình dự đoán cho tin i, trên cùng thang log;
- ŷ_i = e^{ẑ_i} − 1: lương dự đoán của tin i, đổi về triệu đồng/tháng;
- z̄: trung bình của z_i trên n tin.

![Công thức (4.3)](../figures/cong-thuc/4-3.png)
![Công thức (4.4)](../figures/cong-thuc/4-4.png)
![Công thức (4.5)](../figures/cong-thuc/4-5.png)
MAE là độ đo chính, vì đọc được trực tiếp bằng tiền: trung bình mỗi tin sai bao nhiêu triệu đồng. RMSE phạt nặng các sai số lớn. R² tính trên thang log, cùng thang mà mô hình học, và cho biết mô hình giải thích được bao nhiêu phần biến thiên của lương.

Mỗi cấu hình đầu Dense được chạy 5 lần và báo cáo trung bình kèm độ lệch chuẩn. Mô hình được chọn chỉ dựa trên tập dev. Chênh lệch dưới 0,008 macro-F1 trên dev được coi là hòa; khi hòa, đề tài chọn mô hình đơn giản hơn. Tập test được chấm một lần, từ checkpoint đã lưu, không huấn luyện lại.

## 4.2. Thiết lập tham số

Mọi cấu trúc dùng chung một bộ siêu tham số (Bảng 4.1).

**Bảng 4.1: Siêu tham số dùng chung**

| Tham số | Giá trị |
|---|---|
| Bộ tối ưu | AdamW, tốc độ học 3·10⁻⁴, weight decay 0,01 |
| Dropout | 0,3 |
| Kích thước lô | 256 |
| Cắt gradient | 1,0 |
| Số epoch | tối đa 80, dừng sớm sau 12 epoch không cải thiện trên dev |
| Vectơ của bộ mã hóa | trung bình bốn lớp ẩn cuối |
| Đầu vào | chuỗi 11 cột đã che lương (mục 3.2.2) |
| Độ dài tối đa | PhoBERT 256; CafeBERT, XLM-R, ViSoBERT 512; BamiBERT 1.024 token |

Hàm mất mát của bài toán ngành là Cross-Entropy có trọng số lớp hiệu dụng (β = 0,999) và làm mịn nhãn 0,05. Hàm mất mát của bài toán lương là SmoothL1 với β = 0,1 trên log1p của lương, có trọng số theo bảy khoảng lương (Bảng 4.2). Khoảng lương càng ít tin thì trọng số càng lớn.

**Bảng 4.2: Trọng số theo khoảng lương (train, 21.801 tin)**

| Khoảng lương (triệu đồng) | Số tin | Trọng số |
|---|---|---|
| dưới 6 | 977 | 1,441 |
| 6–10 | 3.202 | 0,937 |
| 10–15 | 8.684 | 0,899 |
| 15–20 | 4.563 | 0,908 |
| 20–30 | 3.399 | 0,930 |
| 30–50 | 707 | 1,773 |
| từ 50 | 269 | 3,810 |

### 4.2.1. Đầu Dense

Đầu Dense nhận một vectơ cho mỗi tin: trung bình vectơ của mọi token trong mọi đoạn (mục 2.1.4), có 1.024 chiều với CafeBERT và 768 chiều với bốn bộ mã hóa còn lại. Trước khi vào mạng, mỗi chiều được chuẩn hóa về trung bình 0 và độ lệch chuẩn 1, tính trên train.

Đầu Dense đơn nhiệm gồm bốn lớp, theo thứ tự (Hình 4.1a):

1. LayerNorm trên vectơ đầu vào;
2. lớp kết nối đầy đủ 256 nơ-ron, hàm kích hoạt GELU, dropout 0,3;
3. lớp kết nối đầy đủ 128 nơ-ron, GELU, dropout 0,3;
4. lớp ra: 16 giá trị cho ngành, hoặc một giá trị là log1p của lương.

Bộ mã hóa không được huấn luyện, nên chỉ các lớp này được cập nhật: với CafeBERT, đầu phân loại có 299.408 tham số, đầu lương 297.473. Mỗi cấu hình chạy 5 lần trên CPU.

### 4.2.2. Đầu RNN

Đầu RNN đọc cả dãy vectơ token thay vì một vectơ trung bình. Các đoạn của tin được nối theo đúng thứ tự thành một dãy (mục 2.1.4), rồi đi qua năm bước, vẽ trong khung "thân RNN dùng chung" và hai đầu ra của Hình 4.2:

1. SpatialDropout 0,2: mỗi lần học, mỗi chiều của vectơ bị tắt với xác suất 0,2, và bị tắt trên mọi token cùng lúc, để mạng không dựa vào vài chiều riêng lẻ;
2. hai nhánh song song, BiGRU và BiLSTM, mỗi nhánh đọc dãy theo cả hai chiều; phần đệm bị bỏ qua, nên chiều ngược bắt đầu từ token thật cuối cùng;
3. sau mỗi nhánh, một lớp tích chập một chiều cửa sổ 3 với GELU;
4. gộp trung bình và gộp cực đại trên các token thật của mỗi nhánh, rồi ghép bốn vectơ gộp thành một vectơ;
5. LayerNorm, một lớp kết nối đầy đủ có số nơ-ron bằng kích thước ẩn, GELU, dropout 0,3, rồi lớp ra.

![Hình 4.1](../figures/08-dense.png)

**Hình 4.1: Đầu Dense: (a) đơn nhiệm, (b) đa nhiệm**

Đề tài dùng hai cỡ đầu RNN. Cỡ nhỏ có kích thước ẩn 100 mỗi chiều và 50 kênh tích chập, nên vectơ ghép ở bước 4 có 4 × 50 = 200 chiều. Cỡ này dùng cho các mô hình RNN đơn nhiệm; với CafeBERT, đầu phân loại cỡ nhỏ có 1.658.616 tham số. Cỡ lớn có kích thước ẩn 256 mỗi chiều và 64 kênh, nên vectơ ghép có 256 chiều. Cỡ lớn dùng cho năm mô hình đa nhiệm ở Bảng 4.8.

### 4.2.3. Mô hình đa nhiệm

Mô hình đa nhiệm dùng một thân chung cho hai đầu ra. Với thân Dense, phần chung là LayerNorm và lớp 256 nơ-ron; mỗi đầu ra có lớp 128 nơ-ron và lớp ra riêng (Hình 4.1b). Với thân RNN, phần chung là bước 1 đến bước 4 ở mục 4.2.2; mỗi đầu ra có bước 5 riêng. Hình 4.2 vẽ mô hình chốt theo cách này.

![Hình 4.2](../figures/07-mtl-rnn.png)

**Hình 4.2: Mô hình chốt: CafeBERT đóng băng, thân RNN dùng chung và hai đầu ra**

Với CafeBERT, mô hình đa nhiệm thân Dense có 332.433 tham số, và mô hình chốt có 4.928.401 tham số. Phần mất mát lương được nhân hệ số α = 5 (công thức 2.1). Mỗi đầu ra giữ checkpoint ở epoch tốt nhất của riêng nó trên dev. Với mô hình chốt, đầu ngành tốt nhất ở epoch 19 theo macro-F1, đầu lương ở epoch 78 theo MAE; mô hình chạy đủ 80 epoch.

## 4.3. Môi trường thực nghiệm

Mô hình chốt được huấn luyện trên GPU RTX 5080 16 GB, RAM 61 GB, với Python 3.12 và PyTorch 2.14.1. Quá trình huấn luyện mất 12.715,6 giây, khoảng 3 giờ 32 phút. Các mô hình RNN dùng để so sánh cũng được huấn luyện trên GPU, mỗi mô hình chạy một lần.

Đầu Dense chạy trên máy có GPU RTX 5060. Văn bản được mã hóa trên GPU, còn đầu Dense huấn luyện trên CPU của máy đó, mỗi lần chạy mất 4,7–30,8 giây.

Trước khi chấm test, mọi mô hình được chấm lại trên dev, và kết quả khớp với lần chấm lúc huấn luyện, sai lệch dưới 0,001.

## 4.4. Giai đoạn 1: đầu Dense trên năm bộ mã hóa

Giai đoạn 1 gắn đầu Dense lên vectơ gộp của năm bộ mã hóa. Mọi số trong mục này đo trên dev, là trung bình ± độ lệch chuẩn của 5 lần chạy.

### 4.4.1. Phân loại ngành nghề

**Bảng 4.3: Phân loại với đầu Dense, cắt bỏ phần vượt độ dài tối đa (dev)**

| Bộ mã hóa | macro-F1 | macro-F1 bỏ nhóm nghề khác |
|---|---|---|
| PhoBERT | 0,6182 ± 0,0067 | 0,6538 ± 0,0042 |
| CafeBERT | 0,6231 ± 0,0047 | 0,6581 ± 0,0025 |
| XLM-R | 0,6159 ± 0,0038 | 0,6510 ± 0,0042 |
| ViSoBERT | 0,5795 ± 0,0064 | 0,6099 ± 0,0075 |
| BamiBERT | 0,6149 ± 0,0033 | 0,6500 ± 0,0034 |

CafeBERT cho macro-F1 cao nhất, 0,6231. ViSoBERT thấp nhất, 0,5795.

### 4.4.2. Ước lượng lương

**Bảng 4.4: Ước lượng lương với đầu Dense, cắt bỏ phần vượt độ dài tối đa (dev, triệu đồng)**

| Bộ mã hóa | MAE | RMSE |
|---|---|---|
| PhoBERT | 4,146 ± 0,031 | 8,031 ± 0,105 |
| CafeBERT | 4,122 ± 0,014 | 8,120 ± 0,057 |
| XLM-R | 4,138 ± 0,028 | 8,209 ± 0,034 |
| ViSoBERT | 4,529 ± 0,035 | 8,513 ± 0,088 |
| BamiBERT | 4,159 ± 0,034 | 8,109 ± 0,133 |

CafeBERT có MAE thấp nhất, 4,122 triệu. ViSoBERT kém rõ ở cả hai bài toán: MAE 4,529 triệu, macro-F1 0,5795.

### 4.4.3. Đa nhiệm Dense

**Bảng 4.5: Đa nhiệm với thân Dense, cắt bỏ phần vượt độ dài tối đa (dev)**

| Bộ mã hóa | macro-F1 | MAE (triệu đồng) |
|---|---|---|
| PhoBERT | 0,6116 ± 0,0021 | 4,115 ± 0,032 |
| CafeBERT | 0,6248 ± 0,0033 | 4,092 ± 0,017 |
| XLM-R | 0,6092 ± 0,0070 | 4,158 ± 0,009 |
| ViSoBERT | 0,5818 ± 0,0054 | 4,531 ± 0,055 |
| BamiBERT | 0,6066 ± 0,0069 | 4,171 ± 0,022 |

Với CafeBERT, một mô hình đa nhiệm đạt macro-F1 0,6248 và MAE 4,092 triệu, ngang với hai mô hình đơn nhiệm ở Bảng 4.3 và Bảng 4.4.

### 4.4.4. Cắt bỏ và cắt đoạn

Khi cắt bỏ phần vượt độ dài tối đa, PhoBERT mất 21,6 % số token của train, các bộ mã hóa 512 token mất khoảng 5 %, BamiBERT mất 0,10 % (Bảng 3.5). Cắt đoạn chia tin dài thành nhiều đoạn, nên không mất token nào. Bảng 4.6 so hai cách trên các mô hình đơn nhiệm.

**Bảng 4.6: Cắt bỏ và cắt đoạn với đầu Dense (dev)**

| Bộ mã hóa | macro-F1 cắt bỏ | macro-F1 cắt đoạn | MAE cắt bỏ | MAE cắt đoạn |
|---|---|---|---|---|
| PhoBERT | 0,6182 | 0,6203 | 4,146 | 4,087 |
| CafeBERT | 0,6231 | 0,6296 | 4,122 | 4,103 |
| XLM-R | 0,6159 | 0,6171 | 4,138 | 4,137 |
| ViSoBERT | 0,5795 | 0,5807 | 4,529 | 4,528 |
| BamiBERT | 0,6149 | 0,6144 | 4,159 | 4,159 |

Với CafeBERT, cắt đoạn tăng macro-F1 thêm 0,0064, và cả 5 lần chạy đều tăng. Với PhoBERT, cắt đoạn giảm MAE 0,059 triệu, và cả 5 lần chạy đều giảm. Ở mô hình đa nhiệm, cắt đoạn cho CafeBERT macro-F1 0,6258 và MAE 4,063 triệu; PhoBERT có MAE 4,053 triệu. Từ đây, cắt đoạn là cấu hình chính.

## 4.5. Giai đoạn 2: đầu RNN và đa nhiệm RNN

Giai đoạn 2 thay đầu Dense bằng đầu RNN. Mọi số trong mục này đo trên dev, dùng cắt đoạn, và mỗi cấu hình chạy một lần.

### 4.5.1. RNN đơn nhiệm

**Bảng 4.7: Đầu RNN đơn nhiệm so với đầu Dense cắt đoạn (dev)**

| Bộ mã hóa | macro-F1 RNN | macro-F1 Dense | MAE RNN | MAE Dense |
|---|---|---|---|---|
| PhoBERT | 0,6330 | 0,6203 | 3,540 | 4,087 |
| CafeBERT | 0,6406 | 0,6296 | 3,610 | 4,103 |
| XLM-R | 0,6290 | 0,6171 | 3,556 | 4,137 |
| ViSoBERT | 0,6210 | 0,5807 | 3,715 | 4,528 |
| BamiBERT | 0,6402 | 0,6144 | 3,553 | 4,159 |

Ở cả năm bộ mã hóa, đầu RNN cao hơn đầu Dense 0,011–0,040 macro-F1 và giảm MAE 0,49–0,81 triệu. Đầu lương của PhoBERT, XLM-R và ViSoBERT đạt tốt nhất ở epoch 75–79 trên 80, tức sai số vẫn còn đang giảm khi dừng. Lần chạy lương đầu tiên của CafeBERT dừng giữa chừng ở epoch 53 và được chạy lại.

### 4.5.2. Đa nhiệm RNN

**Bảng 4.8: Đa nhiệm với thân RNN (dev)**

| Bộ mã hóa | macro-F1 | MAE (triệu đồng) |
|---|---|---|
| PhoBERT | 0,6380 | 3,510 |
| CafeBERT | 0,6425 | 3,480 |
| XLM-R | 0,6381 | 3,598 |
| ViSoBERT | 0,6117 | 3,667 |
| BamiBERT | 0,6420 | 3,510 |

Đề tài chọn mô hình đa nhiệm CafeBERT với thân RNN làm mô hình chốt. Trong năm mô hình đa nhiệm ở Bảng 4.8, mô hình này có điểm cao nhất trên dev ở cả hai bài toán: macro-F1 0,6425, MAE 3,480 triệu. Các mô hình RNN đơn nhiệm tốt nhất đạt điểm gần bằng (macro-F1 0,6406 của CafeBERT; MAE 3,540 triệu của PhoBERT), nhưng phải dùng hai mô hình mới làm được hai bài toán. Vì chênh lệch dưới 0,008 macro-F1 được coi là ngang nhau (mục 4.1), đề tài chọn một mô hình đa nhiệm cho gọn. BamiBERT có điểm sát nhất với mô hình chốt (0,6420; 3,510 triệu), nên được ghi là phương án thay thế.

## 4.6. Thử nghiệm xử lý nhãn nhiễu

Mục 1.2 cho thấy cùng một kiểu công việc có thể mang các nhãn ngành khác nhau. Thử nghiệm này kiểm tra xem dạy mô hình bằng nhãn mềm, thay cho một nhãn duy nhất, có giúp bài toán phân loại ngành hay không.

Với nhãn mềm, đích học của mỗi tin train không còn là một ngành duy nhất, mà là tỷ lệ các ngành trong nhóm tin train có cùng tiêu đề, mô tả và yêu cầu với nó. Tin không trùng với tin nào, hoặc thuộc nhóm chỉ có một nhãn, giữ nguyên nhãn cũ. Nhãn ghi trên tin không bị sửa; chỉ đích của hàm mất mát thay đổi, và tập dev vẫn được chấm theo nhãn gốc.

Thử nghiệm dùng CafeBERT, đầu Dense, cắt đoạn, với các siêu tham số ở mục 4.2; mỗi cách chạy 5 lần trên CPU. Trước khi chạy, đề tài đặt ngưỡng: một cách chỉ được giữ nếu tăng ít nhất 0,01 macro-F1 trung bình so với cách gốc. Bảng 4.9 cho kết quả trên dev.

**Bảng 4.9: Nhãn mềm so với cách gốc (CafeBERT, đầu Dense, dev)**

| Cách | macro-F1 | accuracy |
|---|---|---|
| Gốc | 0,6296 ± 0,0023 | 0,6634 |
| Nhãn mềm | 0,6300 ± 0,0029 | 0,6663 |

Nhãn mềm tăng macro-F1 trung bình 0,0004 và accuracy 0,0029; 4 trên 5 lần chạy có macro-F1 tăng. Mức tăng không qua ngưỡng, nên nhãn mềm không được chạy lại trên mô hình chốt. Mức tăng nhỏ này phù hợp với lý thuyết: Cross-Entropy là một quy tắc chấm điểm chuẩn [21], tức lỗi trung bình nhỏ nhất khi mô hình đoán đúng tỷ lệ thật. Vì vậy, khi dữ liệu đã có các bản lặp của cùng một tin, nhãn một ngành cũng dẫn mô hình tới tỷ lệ ngành của nhóm; các nghiên cứu trước cũng thấy độ chính xác chỉ tăng ít [22], [23].

## 4.7. Kết quả của mô hình chốt

**Bảng 4.10: Kết quả của mô hình chốt trên dev và test**

| Độ đo | dev (2.422 tin) | test (6.056 tin) |
|---|---|---|
| macro-F1 | 0,6425 | 0,6262 |
| macro-F1 bỏ nhóm nghề khác | 0,6764 | 0,6653 |
| accuracy | 0,6775 | 0,6684 |
| MAE (triệu đồng) | 3,480 | 3,847 |
| RMSE (triệu đồng) | 7,284 | 10,911 |
| R² trên log1p | 0,667 | 0,642 |
| Tin sai không quá 20 % | 60,5 % | 60,3 % |
| Tin sai không quá 3 triệu | 65,3 % | 63,7 % |

### 4.7.1. Kết quả trên dev

Trên dev, mô hình chốt đạt macro-F1 0,6425, macro-F1 bỏ nhóm nghề khác 0,6764 và accuracy 0,6775. Với lương, MAE là 3,480 triệu và R² trên log1p là 0,667. 60,5 % số tin có lương dự đoán sai không quá 20 %, và 65,3 % số tin sai không quá 3 triệu.

### 4.7.2. Kết quả trên test

Trên test, mô hình chốt đạt macro-F1 0,6262 và MAE 3,847 triệu. So với dev, macro-F1 giảm 0,016 và MAE tăng 0,37 triệu. RMSE tăng từ 7,284 lên 10,911 triệu, trong khi tỷ lệ tin sai không quá 20 % gần như giữ nguyên.

Điểm test này được mở sau khi đề tài đã xem điểm test của một phiên bản trước và kết quả trên VietJobs-37K, nên không phải kết quả giữ kín hoàn toàn.

### 4.7.3. Đối chiếu với các mốc cơ sở

**Bảng 4.11: Mô hình chốt so với các mốc (dev)**

| Mô hình | macro-F1 | MAE (triệu đồng) |
|---|---|---|
| Luôn đoán lớp lớn nhất | 0,0203 | — |
| Luôn đoán trung vị 13,5 triệu | — | 5,586 |
| Dò tuyến tính trên vectơ CafeBERT | 0,5943 | 4,20 |
| Mô hình chốt | 0,6425 | 3,480 |

Luôn đoán lớp lớn nhất cho accuracy 0,1941 nhưng macro-F1 chỉ 0,0203. Dò tuyến tính là một bộ phân loại hoặc hồi quy tuyến tính đặt trên cùng vectơ CafeBERT đã gộp. Mô hình chốt hơn dò tuyến tính 0,0482 macro-F1 và giảm MAE 0,72 triệu.

### 4.7.4. Ba tin minh họa

Mục này lấy ba tin của dev để xem mô hình chốt làm việc trên từng tin. Ba tin ứng với ba tình huống: đoán đúng cả ngành và lương, đoán sai ngành, và đoán sai lương nhiều.

Tin thứ nhất là “Nhân Viên Điều Hành Tour” ở Hà Nội, yêu cầu 1 năm kinh nghiệm. Công việc là đặt vé máy bay, khách sạn, xe và hướng dẫn viên cho tour. Mô hình đoán đúng nhóm du lịch – nhà hàng với xác suất 0,82; nhóm đứng thứ hai là kinh doanh – bán hàng với 0,12. Lương thật là 11,0 triệu đồng, lương đoán là 11,1 triệu đồng.

Tin thứ hai là “Nhân Viên Tư Vấn Du Lịch” ở TP. Hồ Chí Minh. Nhãn thật là du lịch – nhà hàng, nhưng công việc chủ yếu là tư vấn sản phẩm, chốt đơn hàng tại sự kiện du lịch và chăm sóc khách hàng. Mô hình đoán kinh doanh – bán hàng với xác suất 0,41, còn du lịch – nhà hàng chỉ 0,28. Đây là cặp ngành bị nhầm nhiều nhất trên dev (Bảng 4.13, mục 4.8.2). Lương vẫn đoán sát: thật 17,0 triệu đồng, đoán 17,1 triệu đồng.

Tin thứ ba là “Lập Trình Viên Từ N3 (Visa Nhanh)”. Tin yêu cầu tiếng Nhật N3, ghi rõ tuyển thẳng sang Nhật làm việc, và tính các khoản phụ cấp bằng yên. Mô hình đoán đúng nhóm công nghệ thông tin với xác suất 0,87. Lương thật là 80,0 triệu đồng, nhưng lương đoán chỉ 23,5 triệu đồng. Trường quốc gia và địa điểm của tin ghi Việt Nam, Hà Nội, nên dấu hiệu làm việc ở Nhật chỉ nằm trong phần chữ của tin.

Tin thứ hai thuộc kiểu lỗi nhầm cặp ngành được phân tích ở mục 4.8.2.

> **Nguồn số liệu:** `artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/predictions_dev.parquet`
> (`y_true_cat`, `y_pred_cat`, `proba_cat`, `y_true_sal`, `y_pred_sal`) và
> `data/processed/splits-sal17-11c/dev.csv`, dòng 42, 114, 990 (đếm từ 0).

## 4.8. Phân tích lỗi

Mục này trả lời ba câu hỏi theo thứ tự: mô hình chốt khớp tập huấn luyện và tổng quát hóa sang tin chưa thấy đến đâu (mục 4.8.1), bài toán ngành sai ở đâu (mục 4.8.2), và bài toán lương sai ở khoảng lương nào (mục 4.8.3).

### 4.8.1. Phân tích quá trình huấn luyện và khả năng tổng quát hóa

Mục này dùng các đại lượng ở mục 2.4.2. Để có điểm trên train, đề tài chấm lại mô hình chốt trên 21.801 tin train, tại đúng hai checkpoint đã chọn theo dev: epoch 19 cho đầu ngành và epoch 78 cho đầu lương. Điểm trên dev và test lấy từ mục 4.7.

Với bài toán ngành, accuracy trên train, dev và test lần lượt là 0,6805; 0,6775 và 0,6684. Macro-F1 trên ba tập là 0,6976; 0,6425 và 0,6262 (Hình 4.3). Khoảng cách train–dev (mục 2.4.2) là 0,0029 về accuracy và 0,0550 về macro-F1; khoảng cách theo macro-F1 lớn gần 19 lần.

Hai khoảng cách khác nhau vì hai độ đo cân các lớp khác nhau. Accuracy đếm từng tin, nên do các ngành đông tin chi phối; macro-F1 lấy trung bình F1 của 16 ngành, mỗi ngành nặng như nhau. Accuracy gần như không đổi từ train sang dev, tức số tin đoán đúng trên toàn tập giữ được; phần giảm của macro-F1 vì vậy nhiều khả năng nằm ở các ngành ít tin, nơi vài tin đoán sai đã làm F1 của ngành thay đổi nhiều. Đề tài chưa chấm F1 từng ngành trên train, nên chưa chỉ ra được ngành nào giảm. Ngoài ra, ngay trên train, accuracy chỉ 0,6805: gần một phần ba số tin mô hình đã học vẫn bị đoán sai. Từ các số hiện có, đề tài không tách được phần nào của sai số này do mô hình chưa đủ mạnh và phần nào do nhãn nhiễu.

![Hình 4.3](../figures/bv/bv-12c-macro-f1-train-dev-test-khong-tran.png)

**Hình 4.3: Macro-F1 của mô hình chốt trên train, dev, test và hai mốc cơ sở (dev)**

![Hình 4.4](../figures/bv/bv-12b-mae-train-dev-test.png)

**Hình 4.4: MAE của mô hình chốt trên train, dev, test so với hai mốc cơ sở (dev)**

Với bài toán lương, MAE trên train, dev và test lần lượt là 1,051; 3,480 và 3,847 triệu đồng (Hình 4.4). Khoảng cách train–dev về MAE là 2,429 triệu đồng: MAE trên dev gấp 3,3 lần trên train. R² trên log1p là 0,970 trên train và 0,667 trên dev. Đầu lương khớp tin train sát hơn nhiều so với tin chưa thấy, tức có dấu hiệu quá khớp rõ hơn bài toán ngành.

Hai đầu ra đạt kết quả tốt nhất ở hai thời điểm khác nhau. Đầu ngành tốt nhất ở epoch 19 (Hình 4.5). Từ đó tới epoch 80, macro-F1 trên dev giảm từ 0,6425 xuống 0,6161, trong khi mất mát phân loại trên train vẫn giảm từ 1,277 xuống 0,891: nếu học tiếp, đầu ngành quá khớp. Đầu lương vẫn cải thiện trên dev tới epoch 78 (Hình 4.6). Vì vậy đề tài giữ checkpoint riêng cho từng đầu (mục 4.2.3). Khoảng cách train–dev của lương có ngay tại checkpoint tốt nhất trên dev, nên không do học quá lâu.

Đầu RNN quá khớp theo epoch rõ hơn đầu Dense: mức giảm macro-F1 trên dev từ epoch tốt nhất tới epoch cuối có trung vị 0,0157 so với 0,0093 (Hình 4.7). Mô hình chốt chỉ chạy một lần. Với mô hình đa nhiệm thân Dense trên CafeBERT chạy 5 lần, khoảng cách train–dev là 0,0321 ± 0,0120 về macro-F1 và 1,386 ± 0,517 triệu đồng về MAE; độ lệch chuẩn macro-F1 trên dev của các cấu hình Dense chạy 5 lần nằm trong khoảng 0,0023–0,0068. Khoảng cách đo từ một lần chạy vì vậy có thể dao động đáng kể giữa các hạt giống. Từ dev sang test, macro-F1 giảm 0,016 và MAE tăng 0,37 triệu đồng (mục 4.7.2), nên việc chọn mô hình trên dev không đẩy điểm dev lên rõ rệt.

![Hình 4.5](../figures/bv/bv-11b-macro-f1-theo-epoch.png)

**Hình 4.5: Macro-F1 trên dev của mô hình chốt theo epoch; điểm train chấm tại checkpoint chọn**

Tóm lại, bài toán ngành có khoảng cách train–dev nhỏ về accuracy nhưng lớn hơn về macro-F1, và đạt tốt nhất sớm rồi giảm nếu học tiếp. Bài toán lương có khoảng cách train–dev lớn, tức dấu hiệu quá khớp rõ hơn, dù vẫn cải thiện trên dev tới gần epoch cuối. Mục 4.8.2 và 4.8.3 xét lỗi của từng bài toán.

![Hình 4.6](../figures/bv/bv-11c-mae-theo-epoch.png)

**Hình 4.6: MAE trên dev của mô hình chốt theo epoch; điểm train chấm tại checkpoint chọn**

![Hình 4.7](../figures/bv/bv-15-giam-sau-epoch-tot-nhat.png)

**Hình 4.7: Mức giảm macro-F1 trên dev từ epoch tốt nhất tới epoch cuối, 65 lần chạy đầu Dense và 15 lần chạy đầu RNN**

> **Nguồn số liệu:** train: `artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/metrics_train.json`
> (`scripts/score_train_mtl.py`, 2026-12-11); dev, test: `metrics.json`, `metrics_test.json` cùng thư mục; khoảng cách
> train–dev: `artifacts/eda/bias-variance-v3.json`; đường học:
> `history.jsonl`, epoch 19 / 78 / 80; mức giảm và độ lệch chuẩn: `artifacts/eda/variance-v3.json` (khóa
> `best_vs_last`, `seed_spread`). Hình 4.3–4.7: `scripts/t29_figs_483.py`.

### 4.8.2. Lỗi phân loại

Trên dev, mô hình chốt đoán sai 781 trên 2.422 tin. Bảng 4.12 cho F1 của từng ngành trên dev, xếp theo số tin của ngành trong dev.

**Bảng 4.12: F1 của từng ngành của mô hình chốt (dev, 2.422 tin)**

| Ngành | Số tin dev | F1 |
|---|---|---|
| Nhóm nghề khác | 14 | 0,158 |
| Nông nghiệp – năng lượng – môi trường | 19 | 0,698 |
| Ngôn ngữ – dịch thuật | 19 | 0,732 |
| Y tế – dược – chăm sóc sức khỏe | 33 | 0,533 |
| Kỹ thuật điện – điện tử – viễn thông | 67 | 0,509 |
| Giáo dục – đào tạo – nghiên cứu | 81 | 0,717 |
| Xây dựng – kiến trúc – bất động sản | 100 | 0,605 |
| Logistics – vận tải – chuỗi cung ứng | 100 | 0,806 |
| Công nghệ thông tin – kỹ thuật số | 111 | 0,685 |
| Nhân sự – hành chính – pháp chế | 145 | 0,733 |
| Thiết kế – nghệ thuật – giải trí | 162 | 0,538 |
| Sản xuất – lao động phổ thông – cơ khí | 257 | 0,652 |
| Tài chính – kế toán – ngân hàng | 261 | 0,903 |
| Marketing – truyền thông – quảng cáo | 284 | 0,806 |
| Du lịch – nhà hàng – khách sạn | 299 | 0,636 |
| Kinh doanh – bán hàng – chăm sóc khách hàng | 470 | 0,570 |

Cỡ lớp không quyết định ngành nào bị đoán kém. Hai ngành nhỏ nhất sau nhóm nghề khác, nông nghiệp – năng lượng – môi trường và ngôn ngữ – dịch thuật, đạt F1 0,698 và 0,732. Ngành lớn nhất, kinh doanh – bán hàng, chỉ đạt 0,570, vì bị nhầm với các ngành gần nó (Bảng 4.13). Ngành yếu nhất là nhóm nghề khác, F1 0,158; bỏ ngành này, macro-F1 tăng từ 0,6425 lên 0,6764 (Bảng 4.10).

Hình 4.8 cho ma trận nhầm lẫn đầy đủ trên dev. Mỗi ô ghi số tin; màu càng đậm khi tỷ lệ của ô trong hàng ngành thật càng lớn.

**Bảng 4.13: Năm cặp ngành có nhiều nhóm tin xung đột nhãn nhất trong train và số lỗi của cặp đó trên dev**

| Cặp ngành | Lỗi trên dev (hai chiều) | Nhóm tin xung đột trong train |
|---|---|---|
| Du lịch – nhà hàng ↔ kinh doanh – bán hàng | 52 + 53 | 60 |
| Du lịch – nhà hàng ↔ sản xuất – lao động phổ thông | 29 + 9 | 47 |
| Marketing – truyền thông ↔ thiết kế – nghệ thuật | 29 + 14 | 32 |
| Kinh doanh – bán hàng ↔ marketing – truyền thông | 19 + 7 | 31 |
| Kinh doanh – bán hàng ↔ sản xuất – lao động phổ thông | 21 + 23 | 26 |

Năm cặp này chiếm 256 lỗi, tức 32,8 %. Nhóm tin xung đột là các tin giống hệt nhau trên chuỗi 11 cột mà mô hình đọc nhưng mang nhãn khác nhau. Train có 507 nhóm như vậy, gồm 1.034 tin, tức 4,7 % số tin train.

![Hình 4.8](../figures/bv/bv-14-ma-tran-nham-lan.png)

**Hình 4.8: Ma trận nhầm lẫn của mô hình chốt trên dev (2.422 tin)**

62 trong 120 cặp ngành có ít nhất một nhóm tin xung đột, và 733 trên 781 lỗi (93,9 %) nằm ở các cặp này (Hình 4.9). Vì hơn một nửa số cặp ngành được tính, con số này cho thấy lỗi đi cùng nhãn không nhất quán, chưa chứng minh nhãn là nguyên nhân của từng lỗi.

![Hình 4.9](../figures/bv/bv-16b-ty-le-loi-xung-dot.png)

**Hình 4.9: Số lỗi phân loại trên dev thuộc và không thuộc các cặp ngành có tin xung đột nhãn trong train**

48 lỗi còn lại rải trên 30 cặp ngành, nhiều nhất 6 lỗi một cặp. Đọc tiêu đề của 48 tin này thấy ba kiểu lỗi; ba kiểu này chưa được đếm. Kiểu thứ nhất là nhãn đi theo ngành của doanh nghiệp, còn mô hình đoán theo công việc: tin "Data Engineer" mang nhãn tài chính – kế toán và được đoán là công nghệ thông tin. Kiểu thứ hai là tin kiểm thử phần mềm bị đoán sang sản xuất – cơ khí. Kiểu thứ ba là tin bán hàng thuộc một ngành cụ thể bị đoán sang ngành khác.

Nhóm nghề khác có 14 tin dev, và mô hình chốt đoán đúng 3 tin. Các tin còn lại bị kéo về ngành có tên việc gần nhất: bốn tin về thủ tục hải quan, thu mua, thống kê giao nhận và điều hành xe tải bị đoán là logistics – vận tải, tin sửa chữa ô tô bị đoán là sản xuất – cơ khí.

280 tin dev gần trùng một tin train (độ tương đồng Jaccard từ 0,9). Trên 280 tin này, macro-F1 chỉ 0,4747; trên 2.142 tin còn lại, macro-F1 là 0,6551.

> **Nguồn số liệu:** `artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/metrics.json` (F1 từng ngành);
> `artifacts/eda/loi-xung-dot-dev.json` (781, năm cặp, 256, 733, 62 cặp); `artifacts/eda/xung-dot-11c.json` (507 nhóm,
> 1.034 tin); 48 lỗi còn lại: `predictions_dev.parquet` và cột `job_title` của `dev.csv`; nhóm nghề khác:
> `docs/figures/t29-tuan9/2-nhom-khac-dev.csv` (`scripts/t26_tuan9_v3.py` chạy trên mô hình chốt);
> tin gần trùng: `artifacts/eda/near_dup_dev_score-splits-sal17-11c.json`. Hình 4.8, 4.9: `scripts/t29_figs_483.py`.

### 4.8.3. Lỗi ước lượng lương theo khoảng lương

Bảng 4.14 chia tin dev theo bảy khoảng lương, đúng các mốc của Bảng 4.2. Sai lệch là lương đoán trừ lương thật; số âm là đoán thấp.

**Bảng 4.14: Sai số lương của mô hình chốt theo khoảng lương (dev, triệu đồng)**

| Khoảng lương | Số tin | MAE | Sai lệch trung bình |
|---|---|---|---|
| Dưới 6 | 103 | 1,44 | +0,95 |
| 6 – 10 | 361 | 2,40 | +1,99 |
| 10 – 15 | 946 | 2,12 | +0,74 |
| 15 – 20 | 531 | 2,90 | −0,70 |
| 20 – 30 | 361 | 4,93 | −2,99 |
| 30 – 50 | 94 | 11,27 | −9,57 |
| Từ 50 | 26 | 39,69 | −39,69 |

Mô hình đoán cao ở lương thấp và đoán thấp ở lương cao. Dưới 15 triệu đồng, sai lệch trung bình dương; từ 15 triệu đồng trở lên, sai lệch âm và lớn dần theo lương. Cả 26 tin từ 50 triệu đồng đều bị đoán thấp. MAE lớn nhất ở hai khoảng trên cùng, cũng là hai khoảng có ít tin nhất. Hình 4.10 cho thấy cùng xu hướng trên từng tin: 120 tin dev có lương trên 30 triệu đồng, nhưng mô hình chỉ đoán lương trên 30 triệu đồng ở 76 tin.

![Hình 4.10](../figures/bv/bv-17a-luong-that-du-doan-dev.png)

**Hình 4.10: Lương thật và lương đoán của mô hình chốt trên 2.422 tin dev, xếp theo lương thật**

Sau khi che, mức lương vẫn còn lộ trong văn bản của 25 tin dev (mục 3.2.2). MAE trên toàn dev là 3,480 triệu; bỏ 25 tin này, MAE là 3,488 triệu. Lỗ hổng của hàm che vì vậy không làm điểm lương đẹp lên.

> **Nguồn số liệu:** `artifacts/eda/sal-band-final.json` (`scripts/t29_sal_band.py`, khóa `dev.by_band`);
> 25 tin lộ lương: `artifacts/eda/mask-leak-impact-dev.json`. Hình 4.10: `scripts/t29_figs_tuan9.py`
> (`predictions_dev.parquet`).

## 4.9. Đánh giá trên tập dữ liệu ngoài (VietJobs-37K)

VietJobs-37K còn 6.114 tin sau khi xóa trùng. Nhãn ngành được chấm trên 2.814 tin chỉ có một nhãn, qua một bảng quy đổi 60 ngành về 16 nhóm; bảng quy đổi này mới là bản nháp, chưa được duyệt. Nhãn lương là nhãn bạc, có độ chính xác 97,0 % khi kiểm tra bằng tay.

Trên bộ này, mô hình chốt đạt macro-F1 0,6291 nhưng MAE tăng lên 5,994 triệu, và R² trên log1p chỉ còn 0,093. Nguyên nhân đo được là VietJobs-37K chỉ có ba cột văn bản: tiêu đề, mô tả, yêu cầu. Khi bỏ tám trường phụ khỏi dev, MAE của mô hình chốt tăng từ 3,480 lên 5,046 triệu, và macro-F1 giảm từ 0,6425 xuống 0,6234.

Mức đoán thấp ở lương cao trên bộ này lớn hơn trên dev. Với tin từ 30 đến 50 triệu đồng, lương đoán thấp hơn lương thật trung bình 16,28 triệu (dev: 9,57). Với 117 tin từ 50 triệu đồng, mức đoán thấp trung bình là 40,99 triệu.

![Hình 4.11](../figures/bv/bv-17b-luong-that-du-doan-ngoai-1k.png)

**Hình 4.11: Lương thật và lương đoán của mô hình chốt trên mẫu 1.000 tin VietJobs-37K, xếp theo lương thật**

Để xem từng tin, đề tài rút ngẫu nhiên 1.000 trong 2.814 tin có nhãn ngành. Trong mẫu này, 75 tin có lương trên 30 triệu đồng, nhưng mô hình chỉ đoán lương trên 30 triệu đồng ở 13 tin (Hình 4.11). Với ngành, nhân sự – hành chính là ngành đông nhất của mẫu (185 tin); mô hình đoán đúng 64 tin và đoán sang giáo dục – đào tạo 69 tin (Hình 4.12).

Bộ dữ liệu này chỉ dùng để nêu giới hạn của mô hình, không dùng để chọn mô hình.

![Hình 4.12](../figures/bv/bv-18-ma-tran-nham-lan-ngoai-1k.png)

**Hình 4.12: Ma trận nhầm lẫn của mô hình chốt trên mẫu 1.000 tin VietJobs-37K**

> **Nguồn số liệu:** `artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/external_37k/metrics.json`;
> theo khoảng lương: `artifacts/eda/sal-band-final.json` (khóa `vietjobs_37k`); mẫu 1.000 tin:
> `external_37k/sample1k/predictions.parquet` (`scripts/t29_sample1k_h256.py`, `random_state` 20260826).
> Hình 4.11, 4.12: `scripts/t29_figs_tuan9.py`.

## 4.10. Thảo luận

Mục này xét ý nghĩa và giới hạn của các kết quả trên theo bảy câu hỏi: bộ mã hóa, đầu mạng, học đa nhiệm, xử lý tin dài, quá khớp, tổng quát hóa và hạn chế.

Về bộ mã hóa, CafeBERT cho macro-F1 cao nhất với cả đầu Dense (0,6296, cắt đoạn) và đầu RNN đơn nhiệm (0,6406), và cho kết quả tốt nhất ở cả hai bài toán trong năm mô hình đa nhiệm thân RNN (mục 4.5.2). Khoảng cách giữa CafeBERT và BamiBERT nhỏ hơn ngưỡng hòa 0,008, nên hai bộ mã hóa này tương đương trong các cấu hình đã khảo sát. Với bài toán lương ở mô hình đơn nhiệm, PhoBERT có MAE thấp nhất (3,540 triệu với đầu RNN), nên không bộ mã hóa nào tốt nhất ở mọi cấu hình. ViSoBERT thấp nhất ở mọi cấu hình đã chạy.

Về đầu mạng, đầu RNN tốt hơn đầu Dense ở cả năm bộ mã hóa: macro-F1 tăng 1,7–6,9 % và MAE giảm 12,0–18,0 % (mục 4.5.1). Khác biệt chính giữa hai đầu là đầu RNN đọc chuỗi token theo thứ tự, còn đầu Dense đọc một vectơ trung bình (mục 2.2); đề tài không tách riêng phần cải thiện do từng yếu tố. Cái giá là đầu RNN quá khớp theo epoch rõ hơn (mục 4.8.1), và mỗi cấu hình RNN chỉ chạy một lần.

Về học đa nhiệm, mô hình đa nhiệm không làm kém hai bài toán so với mô hình đơn nhiệm của CafeBERT. Với thân Dense, hai cách ngang nhau (macro-F1 0,6248 so với 0,6231; MAE 4,092 so với 4,122 triệu, mục 4.4.3). Với thân RNN, mô hình đa nhiệm đạt macro-F1 0,6425 so với 0,6406 và MAE 3,480 so với 3,610 triệu. Chênh lệch macro-F1 dưới ngưỡng hòa, nên lợi ích rõ nhất là một mô hình làm được cả hai bài toán. Kết quả không đồng đều giữa các bộ mã hóa: với ViSoBERT, macro-F1 đa nhiệm thấp hơn đơn nhiệm (0,6117 so với 0,6210); với XLM-R, MAE đa nhiệm cao hơn (3,598 so với 3,556 triệu). Ngoài ra, mô hình đa nhiệm thân RNN dùng đầu cỡ lớn còn mô hình đơn nhiệm dùng cỡ nhỏ (mục 4.2.2), nên phép so sánh này đổi cùng lúc hai yếu tố.

Về xử lý tin dài, cắt đoạn có lợi rõ với CafeBERT (tăng 0,0064 macro-F1) và với bài toán lương của PhoBERT (giảm 0,059 triệu MAE), cả 5 lần chạy đều theo cùng chiều (mục 4.4.4). XLM-R và ViSoBERT chỉ tăng 0,0012 macro-F1. BamiBERT gần như không phải cắt tin nào (0,24 % số tin, Bảng 3.5), nên hai cách cho kết quả gần như nhau. Mức lợi của cắt đoạn nhỏ so với mức lợi khi đổi đầu Dense sang đầu RNN.

Về quá khớp, bài toán lương có dấu hiệu rõ nhất: MAE trên dev gấp 3,3 lần trên train (mục 4.8.1). Bài toán ngành có khoảng cách nhỏ về accuracy (0,0029) nhưng lớn hơn về macro-F1 (0,0550), và đầu ngành giảm trên dev sau epoch 19 nếu học tiếp; việc giữ checkpoint theo dev tránh được phần giảm này.

Về tổng quát hóa, trên VietJobs-37K macro-F1 của mô hình chốt (0,6291) gần với trên test (0,6262), nhưng MAE tăng từ 3,847 lên 5,994 triệu và R² trên log1p chỉ còn 0,093 (mục 4.9). Bài toán ngành giữ được kết quả, còn bài toán lương phụ thuộc nhiều vào tám trường phụ mà bộ ngoài không có. Kết quả ngành trên bộ này còn phụ thuộc bảng quy đổi 60 ngành về 16 nhóm chưa được duyệt.

Về hạn chế, các kết quả thực nghiệm chỉ ra: nhóm nghề khác có F1 chỉ 0,158 (mục 4.8.2); lỗi phân loại dồn vào vài cặp ngành gần nhau; cả 26 tin dev có lương từ 50 triệu đồng đều bị đoán thấp (mục 4.8.3); trên 280 tin dev gần trùng một tin train, macro-F1 chỉ 0,4747, và trên test có 710 tin (11,7 %) gần trùng một tin train (độ tương đồng Jaccard từ 0,9); các mô hình RNN và mô hình chốt chỉ chạy một lần, nên độ dao động của chúng chưa đo được. Chương 5 tổng hợp các hạn chế này.

---

[← Chương 3](04-chuong-3-phuong-phap.md) · [Chương 5 →](06-chuong-5-he-thong.md)
