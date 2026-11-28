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

**Nguyên lý.** Học đa nhiệm cho hai bài dùng chung một phần thân (trunk). Mỗi bài giữ một đầu ra riêng. Thân nhận gradient từ cả hai loss.

**Áp dụng ở đây.** Thân đọc họ `masked`, vì bài lương chỉ được đọc cột đã che (§3.4). Thân: LayerNorm → Linear 1024→256 → GELU → Dropout 0,3, trên vectơ CafeBERT 512 token đã gộp. Hai đầu, mỗi đầu Linear 256→128 → GELU → Dropout → Linear ra 16 lớp hoặc 1 giá trị `log1p` lương. Loss là `CE + α · SmoothL1`; phần lương chia cho số tin có lương trong batch, nên 28,5 % tin không có lương chỉ góp vào loss phân lớp.

**Khác mặc định.** α = 5 thay vì 1: ở α = 1, loss lương chỉ bằng 0,06 lần loss phân lớp, nên thân gần như chỉ học cho phân lớp. α được chọn bằng quét trên `dev` (§4.4.3).

> **Nguồn số liệu:** `artifacts/dl-mtl-cafe512-a1-s42/history.jsonl` (epoch 9), `artifacts/dl-mtl-cafe512-a{1,5,10,20}-s42/metrics.json`.

### 3.7.5. Nối hai encoder đông lạnh (T12.1)

**Nguyên tắc.** Hai encoder đông lạnh cho hai góc nhìn khác nhau về cùng một tin: PhoBERT (768 chiều, văn bản đã tách từ, 256 token) và CafeBERT (1024 chiều, văn bản chưa tách từ, 512 token). Thay vì chọn một, head dense nhận vectơ nối `[PhoBERT ‖ CafeBERT]` có 1792 chiều. **Áp dụng.** Tùy chọn `--concat-encoder cafebert --concat-max-len 512` của `train_dl.py`, chỉ dùng với `--head dense`, mặc định tắt. Không nhúng lại: hai cache `.npy` đã có được đọc trực tiếp. Chuẩn hoá theo từng chiều vẫn tính trên `train` như §3.7.3, nay trên 1792 chiều. **Ràng buộc thứ tự hàng.** Hai cache chỉ được ghép khi sidecar của cả hai cùng split, cùng họ cột và cùng số dòng với `split` (`encode.check_same_rows`); thứ tự hàng do `D.load_split` quyết định nên ba khoá này là bằng chứng. **Quy tắc 3.** Bài toán lương đọc họ `masked` cho cả hai encoder (`cafebert-{train,dev}-masked-len512.npy` và `train/dev-masked-len256.npy`); phân loại đọc họ `raw`. Hàm kiểm tra từ chối ghép khác họ. **Lý do chọn.** Đo bằng 5 seed, §4.4.4: nối giảm MAE lương so với mỗi encoder đơn ở cả 5 seed, phân loại tăng nhẹ macro-F1 (KTC sát 0).

> **Nguồn số liệu:** `src/vietjobs/dl/train_dl.py`, `src/vietjobs/dl/encode.py` (`check_same_rows`); `artifacts/t121/summary.json`; [06 §5.8](../06-baseline-dl.md).

## 3.8. Các độ đo đánh giá

### 3.8.1. Bài toán phân loại ngành nghề

**Độ đo chính: macro-F1.** Lớp lớn nhất gấp hơn 25 lần lớp nhỏ nhất, nên accuracy sẽ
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

1. **Mọi mô hình được thử cùng một số cấu hình.** So "cái tốt nhất trong chín lần
   thử" với "lần thử đầu tiên" là so công sức tinh chỉnh, không phải so thuật toán.
2. **Mỗi lần chạy đều lưu dự đoán từng dòng.** Không có nó thì lần chạy đó **không
   ghép cặp được** với lần chạy nào khác.
3. **Quyết định bằng bootstrap ghép cặp, không bằng độ lệch chuẩn.** Dùng **một** ma
   trận chỉ số dùng chung cho mọi mô hình được so, rồi đọc `P(A > B)`. Ngưỡng:
   **> 0,975 hoặc < 0,025** là khác biệt rõ; quanh 0,5 là không phân biệt được.

Độ lệch chuẩn theo từng mô hình vẫn được báo cáo nhưng **không dùng để ra quyết
định**: nó trả lời "điểm số này dịch chuyển bao nhiêu nếu đổi tập dev", trong khi câu
hỏi cần trả lời là "A có thắng B trên đúng những dòng đó không". Hai mô hình thường
sai trên cùng những tin mơ hồ, nên phép so ghép cặp nhạy hơn hẳn.

> **Nguồn số liệu:** [03-protocol.md](../03-protocol.md) §4 và §7 ·
> [05-phan-tich-du-lieu.md](../05-phan-tich-du-lieu.md) ·
> [06-baseline-dl.md](../06-baseline-dl.md) §2 và §5.4.

---

# CHƯƠNG 4. THỰC NGHIỆM VÀ ĐÁNH GIÁ

> Mọi số trong chương đo trên lược đồ chia hai tầng 8:2 rồi 9:1 (tập `dev` 3.812
> dòng); `test` chưa được đọc.

---

## 4.1. Thiết lập thực nghiệm

### 4.1.1. Cấu hình phần cứng và phần mềm

**Bảng 4.1: Môi trường thực nghiệm**

| Thành phần | Cấu hình |
|---|---|
| Thiết bị huấn luyện | macOS arm64, **`device=cpu`** cho mọi lần chạy `*-cpu-0920` — mặc định từ 2026-09-20 vì `mps` không tái lập được (§4.3.2). Các lần chạy `*-s2` cũ dùng `device=mps` (ghi trong `artifacts/<run_id>/env.json`) |
| Tăng tốc GPU | Không CUDA |
| Hệ điều hành | macOS |
| Môi trường 1 | Python ≥ 3.10 — dữ liệu, xử lý tiếng Việt, độ đo, kiểm thử |
| Môi trường 2 | Python 3.9 — gói `dl/`, do `torch` không còn bản dựng cho macOS Intel sau 2.2.2 |
| Mô hình nền | PhoBERT-base-v2, 135 triệu tham số, đóng băng |

Việc tách **hai môi trường ảo riêng biệt** không phải một lựa chọn thẩm mỹ mà là một
ràng buộc bắt buộc: thư viện `torch` không phát hành bản dựng cho macOS x86_64 sau
phiên bản 2.2.2 và không có bản nào cho Python 3.14. Toàn bộ đường dữ liệu (`dl/text.py`)
được viết để **không phụ thuộc torch**, nhờ đó bộ kiểm thử đường dữ liệu vẫn chạy được
ở môi trường chính, nơi không có torch.

### 4.1.2. Chi phí tính toán

**Bảng 4.2: Chi phí từng khâu**

| Khâu | Chi phí đo được |
|---|---|
| Tách từ 47.707 tin (một lần, ghi vào đĩa) | **780,3 giây**, 0 lỗi |
| Nhúng PhoBERT `train` + `dev` (T1.2, 38.166 tin × 2 họ cột) | khoảng **63–64 tin/giây** |
| Một epoch trên vectơ đã lưu đệm | khoảng 10–15 giây trên máy rảnh |

> **Lưu ý khi đọc cột thời gian trong [04-results.md](../04-results.md):** các lần
> chạy này chồng lấn nhau trên cùng một máy 6 nhân, nên **số giây không so sánh được
> giữa các dòng**.

### 4.1.3. Những gì mỗi lần chạy phải ghi lại

Một lần chạy học sâu kéo dài nhiều
epoch, có thể hỏng giữa chừng, và **lý do hỏng nằm ở đường cong học chứ không nằm ở
con số cuối**. Vì vậy mỗi lần chạy ghi thêm:

**Bảng 4.3: Các tệp bắt buộc của một lần chạy**

| Tệp | Nội dung | Vì sao bắt buộc |
|---|---|---|
| `history.jsonl` | một dòng JSON mỗi epoch: mất mát, độ đo trên dev, số giây | Không có nó thì không phân biệt được thiếu khớp / quá khớp / sai tốc độ học |
| `config.json` | mọi siêu tham số + hạt giống | Một lần chạy không tái lập được thì không có giá trị làm số liệu |
| `env.json` | thiết bị, phiên bản thư viện, encoder | Hai lần chạy trên hai máy có thời gian không so sánh được |
| `best.pt` | trọng số tại epoch tốt nhất trên dev | Sập ở giờ thứ hai thì mất trắng |
| `predictions_<eval>.parquet` | dự đoán từng dòng | Để đọc lỗi thật sau khi chạy xong |

Ngoài ra mỗi lần chạy ghi **đúng một dòng** vào `04-results.md`, và tệp này là
**chỉ-thêm**: một dòng đã viết không bao giờ được sửa. Một thí nghiệm thất bại vẫn là
dữ liệu — nó ghi lại thứ đã thử và không chạy được, và đó chính là thứ ngăn ta thử
lại nó ba tuần sau.

---

## 4.2. Hệ thống mốc cơ sở hai tầng

Đây là đóng góp phương pháp luận chính của chương. Một điểm số không có mốc so sánh
là một con số không đọc được. Đề tài dựng **hai tầng mốc**, mỗi tầng trả lời một câu
hỏi khác nhau.

**Bảng 4.4: Hai tầng mốc cơ sở (dev 3.812 tin)**

| Tầng | Mốc | Trả lời câu hỏi |
|---|---|---|
| 1. Ngây thơ, không mô hình | phân loại: macro-F1 **0,0214** · lương: MAE **5,70 triệu** · RMSE **10,52** · disclosed: acc **0,7078** | "Không cần học gì thì đạt bao nhiêu?" |
| 2. Dò tuyến tính trên chính vectơ | `probe-cat-0920` macro-F1 **0,5898** · `probe-sal-0920` MAE **4,42** · RMSE **8,36** | "Đặc trưng tồi, hay đầu mô hình hỏng?" |

Tầng 2 là tầng ít gặp nhất trong các báo cáo cùng dạng nhưng lại hữu ích nhất khi
gỡ lỗi. Một mô hình tuyến tính có nghiệm lồi và không có tốc độ học để chỉnh sai —
nếu nó đạt 0,59 trên chính bộ vectơ đó, thì vấn đề chắc chắn **không** nằm ở đặc
trưng. §4.6 cho thấy tầng mốc này đã cứu một lần chạy hỏng như thế nào.

Ngoài ra còn một mốc trần đáng chú ý: **biết trước 100 % nhãn ngành nghề** rồi đoán
trung vị của ngành chỉ đạt MAE **5,57 triệu**, tức chỉ hơn mốc ngây thơ **2,1 %**.
Nếu nhánh hồi quy chỉ về được quanh 5,6 triệu thì nó chưa đọc được gì từ văn bản —
nó chỉ đang đoán trung vị theo một đường vòng.

> **Nguồn số liệu:** tầng 1 và mốc trần — `artifacts/eda/summary.json` khoá `floors`
> (khớp trên `train`, chấm trên `dev`); tầng 2 — dòng `probe-cat-0920`, `probe-sal-0920`
> trong [04-results.md](../04-results.md).

---

## 4.3. Kết quả bài toán phân loại ngành nghề

Đây là **mô hình nền thứ nhất** của đề tài. Toàn bộ điều kiện của lần chạy được ghi
lại ngay dưới đây, để đọc chương này là đủ dựng lại lần chạy, không cần mở thêm tệp
nào khác.

**Bảng 4.5a: Hồ sơ lần chạy `dl-cat-ce-cpu-0920`**

| Hạng mục | Giá trị |
|---|---|
| Lệnh | `python -m vietjobs.dl.train_dl --task category --run-id dl-cat-ce-cpu-0920` (biến `PYTHONPATH=src`) |
| Môi trường | Môi trường 2 — Python 3.9.6, `torch` 2.2.2, `transformers` 4.46.3, `numpy` 1.26.4, `pandas` 2.3.3, `scikit-learn` 1.6.1, **`device=cpu`**, macOS arm64 |
| Ngày chạy | 2026-09-20 |
| Hàm mất mát | `CrossEntropyLoss`, không cân bằng lớp |
| Bộ mã hoá | `vinai/phobert-base-v2`, **đóng băng**; vectơ nạp lại từ đệm `train`/`dev` họ `raw`, `len256` |
| Cột đọc vào | `job_title_seg` · `description_seg` · `requirements_seg` |
| Kiến trúc đầu ra | LayerNorm → 768→256 → GELU → dropout 0,3 → 256→128 → GELU → dropout → 128→**16 lớp** (§3.7.1) |
| Siêu tham số | lr 3e-4 · batch 256 · weight decay 0,01 · cắt gradient 1,0 · chuẩn hoá đầu vào · tối đa 40 epoch, dừng sớm sau 8 epoch không cải thiện · hạt giống 42 |
| Dữ liệu | khớp trên `train` 34.354 tin; chấm trên `dev` 3.812 tin; `test` không đụng tới |
| Epoch tốt nhất | 11/19 |
| Tái lập | chạy ba lần cho cùng một kết quả tới chữ số cuối (§4.3.2) |

> **Nguồn số liệu:** `artifacts/dl-cat-ce-cpu-0920/config.json`,
> `artifacts/dl-cat-ce-cpu-0920/env.json`, `artifacts/dl-cat-ce-cpu-0920/metrics.json`,
> `data/processed/manifest.json`.

**Bảng 4.5: Kết quả phân loại ngành nghề (dev 3.812 tin)**

| Lần chạy | Hàm mất mát | macro-F1 | F1 | acc | epoch tốt nhất |
|---|---|---|---|---|---|
| *mốc ngây thơ* | luôn đoán lớp đa số | *0,0214* | *0,0705* | *0,2062* | — |
| `probe-cat-0920` | — (LogReg trên **cùng** bộ vectơ) | 0,5898 | 0,6271 | 0,6388 | — |
| **`dl-cat-ce-cpu-0920`** | **CrossEntropyLoss** (Dense) | **0,6030** | **0,6413** | 0,6501 | 11/19 |
| `dl-cat-focal-cpu-0920` | FocalLoss (γ=2), Dense | 0,5972 | 0,6343 | 0,6427 | 11/19 |
| `dl-cat-rnn-ce` | CrossEntropyLoss (Bi-GRU‖Bi-LSTM→CNN, T8) | 0,6046 | 0,6567 | 0,6655 | 8/16 |
| `dl-cat-rnn-focal` | FocalLoss (γ=2), cùng head | 0,6033 | 0,6451 | 0,6529 | 9/17 |
| `dl-cat-cafe-dense` | CrossEntropyLoss (Dense), encoder CafeBERT, 256 token (T8.6) | 0,6058 | 0,6491 | 0,6571 | 13/21 |
| `dl-cat-cafe-dense-512` | như trên, 512 token | 0,6077 | 0,6426 | 0,6495 | 24/32 |
| `dl-cat-cafe-dense-512-x512` | như trên + lớp ẩn 512 (1024→512→256→128→16, T8.10) | 0,5930 | 0,6389 | 0,6445 | 5/13 |

Hai dòng `*-cpu-0920` dùng cùng kiến trúc và cùng siêu tham số của Bảng 4.5a,
trên `device=cpu`, và **tái lập được từng chữ số**; §4.3.2 giải thích vì sao
điều đó phải được nói ra. Hai dòng `dl-cat-rnn-*` chạy trên GPU Colab
(`device=cuda`) và **không** tái lập được từng chữ số cùng lý do `mps` không
tái lập được ở §4.3.2 — xem §4.4.2 cho phần đối chiếu có bootstrap. `F1` là F1
trung bình có trọng số theo số mẫu mỗi lớp; `macro-F1` cho mọi lớp trọng số
bằng nhau và vẫn là chỉ số chọn mô hình.

> **Nguồn số liệu:** `artifacts/dl-cat-ce-cpu-0920/metrics.json`,
> `artifacts/dl-cat-focal-cpu-0920/metrics.json`, các dòng `dl-cat-ce-cpu-0920` /
> `dl-cat-focal-cpu-0920` / `probe-cat-0920` trong [04-results.md](../04-results.md),
> mốc ngây thơ từ `artifacts/eda/summary.json` (T1.1), và
> `data/eda_xlsx/ket_qua_chay.xlsx` sheet `01_Phan_Lop` (Rule 13).

`f1_macro_no_junk` — macro-F1 khi loại lớp `nhóm_nghề_khác` (25 dòng) — là **0,6458**
cho `dl-cat-ce-cpu-0920` và 0,6395 cho `dl-cat-focal-cpu-0920`. Riêng lớp này đã kéo
con số tổng xuống 0,043.

Mạng dense chỉ hơn tầng dò tuyến tính **0,0132** macro-F1 trên cùng bộ vectơ (0,6030
so với 0,5898). Phần lớn tín hiệu
mà mô hình tuyến tính khai thác được, mạng phi tuyến cũng khai thác được; năng lực
tính toán thêm chỉ mua được một khoảng cải thiện nhỏ và ổn định, không phải một mức
khác biệt về chất.

### 4.3.1. Nhận xét

**Focal loss thua CrossEntropy 0,0058 macro-F1** (0,5972 so với 0,6030).
`FocalLoss` (`dl/focal_loss.py`, bản itakurah/focal-loss-pytorch) nhân cross-entropy từng mẫu với `(1-p_t)^γ`, tức
cân theo *độ khó* của mẫu thay vì *độ hiếm* của lớp — đúng cơ chế được kỳ vọng
sẽ giúp trên bộ dữ liệu lệch 27:1. Nó không giúp. Khoảng cách 0,0058 lớn hơn
biên nhiễu 0,003 đo ở §4.3.2, nên đây là kết luận thật chứ không phải dao động
giữa hai lần chạy. Cả hai lần chạy dùng đúng cùng kiến trúc, cùng siêu tham số,
cùng hạt giống và cùng thiết bị; khác biệt duy nhất là hàm mất mát.

**`--class-weight` cũng là một phép đánh đổi, không phải một cải thiện:**
macro-F1 giảm 0,0315 (`dl-cat-s2` 0,6025 → `dl-cat-s2-cw` 0,5710). Nó kéo mô
hình về phía các lớp nhỏ, đúng như thiết kế; mặc định để tắt. Hai lần chạy này
đo trên `device=mps` ngày 15/09 nên từng con số riêng lẻ không tái lập được,
nhưng khoảng cách 0,0315 vượt xa biên nhiễu nên kết luận vẫn đứng.

Lần chạy phân kỳ `dl-cat-h256` (macro-F1 0,0420) được giữ lại ở §4.6: thiếu chuẩn
hoá và cắt gradient, và chính bài học đó đã dẫn tới cấu hình ở trên.

### 4.3.2. Tái lập: vì sao mọi lần chạy đều đặt trên `cpu`

Ngày 2026-09-20, khi chạy lại mô hình nền để đo bằng bộ chỉ số mới,
`dl-cat-s2` (chạy 15/09, macro-F1 0,6025) **không tái lập được**: cùng hạt
giống, cùng dữ liệu, cùng mã nguồn, kết quả ra 0,6013.

Truy nguyên bằng cách dựng một cây làm việc git tại đúng commit `12a847c1` của
lần chạy cũ rồi chạy **mã nguồn nguyên bản** ngày hôm đó — cũng ra 0,6013. Vậy
nguyên nhân không nằm ở thay đổi mã. Loại trừ tiếp: bộ đệm vectơ (không đổi từ
13/09), tệp chia và `manifest.json` (không đổi từ 10/09), kiến trúc, hạt giống,
`torch` 2.2.2, cùng chuỗi `platform`.

Nguyên nhân là **thiết bị**:

| Thiết bị | macro-F1 qua các lần chạy cùng cấu hình | Thời gian |
|---|---|---|
| `mps` | 0,6012 · 0,6013 · 0,6013 · 0,6013 · 0,6025 · 0,6041 · 0,6041 · 0,6041 | 13–15 giây |
| `cpu` | 0,6030 · 0,6030 · 0,6030 (giống tới chữ số cuối) | 12–16 giây |

Biên dao động của `mps` là **0,003 macro-F1**, lớn hơn phần lớn khác biệt mà
chương này muốn đo. `cpu` cho đúng một số mỗi lần và **không chậm hơn**: mạng
dense chỉ 768→256→128→16, quá nhỏ để GPU có lợi ích. Từ đó `train_dl.py` mặc
định `--device cpu`.

Ba hệ quả ràng buộc cách đọc mọi bảng trong chương:

1. Các lần chạy `*-cpu-0920` tái lập được; các lần chạy `-s2` (trên `mps`) thì
   không, và được giữ lại như dữ liệu lịch sử.
2. Trên các lần chạy `mps` cũ, **mọi chênh lệch dưới 0,003 macro-F1 là nhiễu**.
   Hai kết luận của §4.3.1 vẫn đứng vì vượt xa biên đó: `--class-weight`
   (−0,0315) và focal loss (−0,0058).
3. `env.json` từ nay ghi thêm `numpy`, `pandas`, `scikit-learn` — ba thư viện
   mà việc không ghi lại đã khiến lần truy nguyên này dài hơn cần thiết.

Nhánh hồi quy không lộ vấn đề theo cách đó: `dl-sal-s2` tái lập trên `mps` tới
chữ số cuối (MAE 4,14868613775178). Nhưng chuyển sang `cpu` vẫn đổi kết quả
(4,13 triệu, hội tụ ở epoch 19 thay vì 26) — hai thiết bị là hai đường số học
khác nhau, nên §4.4 dùng lần chạy `cpu` cho nhất quán.

> **Nguồn số liệu:** `artifacts/dl-cat-ce-cpu-0920/`, `artifacts/dl-cat-s2/`,
> `data/eda_xlsx/ket_qua_chay.xlsx` sheet `00_Runs` (cột `device`), và
> AGENTS.md Rule 13 điều 5.


### 4.3.3. T23 — phân loại trên lược đồ chia v3 `splits-sal17-11c` (Dense, MTL Dense)

Lược đồ v3 dùng một bộ dữ liệu khác hẳn các mục trên, nên số ở mục này **không so được** với Bảng 4.5–4.20. Mục này chỉ so các encoder và các cấu trúc với nhau, trên cùng `dev`.

**Hồ sơ lần chạy (Quy tắc 10).**
1. *Đã chạy:* T23.2–T23.5, ngày 25/11/2026. Lệnh `powershell -ExecutionPolicy Bypass -File scripts\run_t23_windows.ps1 pooled dense` trên máy desktop Windows 11 (Ryzen 7 7800X3D, RTX 5060 8 GB), môi trường `.venv-dl` Python 3.12, torch 2.11.0+cu128, transformers 4.46.3. Encode trên `cuda` (09:18–09:59), huấn luyện trên `cpu` (09:59–10:22). Đọc `train` và `dev`, chấm `dev` (2.422 tin). `run_id`: `dl-cat-{enc}-dense-sal17-s{42..46}` và `dl-mtl-{enc}-dense-sal17-s{42..46}`.
2. *Mô hình:* encoder đóng băng, vectơ trung bình 4 lớp cuối (`last4`) rồi gộp trung bình theo token; Dense hidden 256 (§3.7). AdamW lr 3e-4, weight decay 0,01, dropout 0,3, batch 256, tối đa 80 epoch, `patience` 12; mọi run dừng sớm theo `patience`. Hàm mất mát: CE với trọng số lớp *effective number* β 0,999 và label smoothing 0,05. MTL Dense dùng trunk chung (§3.7.4), α = 5. 5 seed (42–46) mỗi encoder.
3. *Xử lý dữ liệu:* lược đồ v3 lấy 47.707 tin sau khử trùng, loại 5.220 tin xung đột nhãn trên 17 cột, giữ 30.279 tin có công bố lương, rồi chia 8:2 → 9:1 với seed 20260826: train 21.801 / dev 2.422 / test 6.056. Cả hai bài đọc họ cột `masked` (Quy tắc 3); văn bản là 3 cột gốc với 8 trường thêm nối vào `requirements_masked`.
4. *Xử lý tiếng Việt:* các bước như §3.3. PhoBERT đọc văn bản đã tách từ, 256 token; CafeBERT, XLM-R, ViSoBERT đọc văn bản chưa tách từ, 512 token; BamiBERT 1024 token. Phần bị cắt ở Bảng 4.21.
5. *Phân tích tiền xử lý và mốc:* ⛔ **CHƯA CÓ SỐ LIỆU** (T23): mốc không mô hình trên lược đồ v3.

**Bảng 4.21: Phần bị cắt theo encoder (train 21.801 tin, lược đồ v3)**

| Encoder | Độ dài tối đa | Tin bị cắt | Token bị mất |
|---|---|---|---|
| PhoBERT | 256 | 67,4 % | 21,4 % |
| CafeBERT | 512 | 18,7 % | 5,2 % |
| XLM-R | 512 | 18,7 % | 5,2 % |
| ViSoBERT | 512 | 17,3 % | 5,0 % |
| BamiBERT | 1024 | 0,24 % | 0,10 % |

**Bảng 4.22: Phân loại trên `dev` lược đồ v3, trung bình ± độ lệch chuẩn mẫu trên 5 seed**

| Encoder | Dense F1-macro | Dense F1-macro bỏ lớp "nhóm nghề khác" | MTL Dense F1-macro |
|---|---|---|---|
| PhoBERT | 0,6182 ± 0,0067 | 0,6538 ± 0,0042 | 0,6116 ± 0,0021 |
| CafeBERT | **0,6231 ± 0,0047** | **0,6581 ± 0,0025** | **0,6248 ± 0,0033** |
| XLM-R | 0,6159 ± 0,0038 | 0,6510 ± 0,0042 | 0,6092 ± 0,0070 |
| ViSoBERT | 0,5795 ± 0,0064 | 0,6099 ± 0,0075 | 0,5818 ± 0,0054 |
| BamiBERT | 0,6149 ± 0,0033 | 0,6500 ± 0,0034 | 0,6066 ± 0,0069 |

CafeBERT cao nhất ở cả Dense và MTL Dense. PhoBERT, XLM-R và BamiBERT cách CafeBERT 0,007–0,008 F1-macro ở Dense, tức khoảng 1–2 lần độ lệch chuẩn giữa seed. ViSoBERT thấp hơn rõ, khoảng 0,04, nhưng không sụp đổ. Với PhoBERT, 8 trường thêm nằm ở cuối chuỗi, đúng phần bị cắt (Bảng 4.21).

**Cắt đoạn thay cắt bỏ (T23.5c).** Bảng 4.21 cho thấy PhoBERT bỏ 21,4 % token, còn BamiBERT gần như không bỏ gì, nên Bảng 4.22 so các encoder trên lượng văn bản khác nhau. Lần chạy đối chứng giữ nguyên mọi thứ, chỉ đổi cách xử lý tin dài: `encode.py --chunked` chia tin thành các đoạn liền nhau dài `max_len` (kể cả token đặc biệt), nhúng từng đoạn, rồi lấy trung bình mọi token của mọi đoạn. Tin vừa một đoạn cho đúng vector cũ; trên PhoBERT, 799 tin `dev` ngắn trùng tuyệt đối. Cùng lệnh, cùng máy, cùng ngày 25/11/2026 (`run_t23_windows.ps1 chunk`), `run_id` `dl-{cat,mtl}-{enc}-dense-sal17chunk-s{42..46}`.

**Bảng 4.24: Phân loại trên `dev` lược đồ v3 khi cắt đoạn; Δ là trung bình hiệu số cùng seed so với Bảng 4.22, ngoặc là số seed tăng trên 5**

| Encoder | Dense F1-macro | Δ | MTL Dense F1-macro | Δ |
|---|---|---|---|---|
| PhoBERT | 0,6203 ± 0,0044 | +0,0021 (4) | 0,6161 ± 0,0061 | +0,0045 (3) |
| CafeBERT | **0,6296 ± 0,0023** | **+0,0064 (5)** | **0,6258 ± 0,0032** | +0,0010 (2) |
| XLM-R | 0,6171 ± 0,0038 | +0,0012 (3) | 0,6138 ± 0,0052 | +0,0045 (4) |
| ViSoBERT | 0,5807 ± 0,0033 | +0,0012 (2) | 0,5765 ± 0,0068 | −0,0053 (0) |
| BamiBERT | 0,6144 ± 0,0033 | −0,0006 (0) | 0,6063 ± 0,0062 | −0,0004 (4) |

Chỉ CafeBERT Dense tăng ở cả 5 seed, khoảng 2 lần độ lệch chuẩn của hiệu số. Với PhoBERT, đọc thêm phần đuôi gần như không đổi bài phân loại: phần đầu tin (tiêu đề, mô tả) đã đủ để đoán ngành.

> ⛔ **CHƯA CÓ SỐ LIỆU** (T23.6, T23.6b): `test` và `ext37k` của các run trên.

> **Nguồn số liệu:** `artifacts/dl-{cat,mtl}-{phobert,cafebert,xlmr,visobert,bamibert}-dense-sal17{,chunk}-s{42..46}/metrics.json`, `env.json`; các dòng `*-dense-sal17-*` và `*-dense-sal17chunk-*` trong [04-results.md](../04-results.md); cổng vector trùng: `logs/t23-chunk-gate.txt`; Bảng 4.21: `artifacts/embeddings/splits-sal17-11c/*-train-masked-len*-last4.json` (`truncated_frac`) và `logs/t23-truncation.txt`.

### 4.3.4. T23 — phân loại bằng đầu RNN trên lược đồ v3 (cắt đoạn)

Cùng dữ liệu, cùng xử lý tiếng Việt và cùng siêu tham số chung như §4.3.3; chỉ đổi đầu phân loại.

**Hồ sơ lần chạy (Quy tắc 10).**
1. *Đã chạy:* T23.7–T23.10, từ 25/11 đến 28/11/2026, một seed (42), trên `cuda`. Lệnh `powershell -ExecutionPolicy Bypass -File scripts\run_t23_windows.ps1 rnn:<encoder>` trên máy desktop (RTX 5060 8 GB, torch 2.11.0+cu128) cho PhoBERT, CafeBERT, XLM-R, ViSoBERT; `scripts/vast_run_t23.sh` trên vast đợt 29 (RTX 5060 Ti 16 GB, torch 2.14.1+cu132) cho BamiBERT. Đọc `train` và `dev`, chấm `dev` (2.422 tin). `run_id`: `dl-cat-{enc}-rnn-sal17chunk-s42` và `dl-mtl-{enc}-rnn-sal17chunk-s42`.
2. *Mô hình:* encoder đóng băng, vectơ từng token `last4` (không gộp); đầu BiGRU-LSTM-CNN (§3.7) với `--hidden 100 --conv-channels 50`. Cùng AdamW, lr 3e-4, weight decay 0,01, dropout 0,3, tối đa 80 epoch, `patience` 12; CE với trọng số lớp *effective number* β 0,999 và label smoothing 0,05. MTL RNN dùng trunk RNN chung, α = 5.
3. *Xử lý dữ liệu:* như §4.3.3 mục 3.
4. *Xử lý tiếng Việt:* như §4.3.3 mục 4, nhưng tin dài không bị cắt: các đoạn dài `max_len` được nối thành một dãy token duy nhất, không trần độ dài (`--pooling none --chunked`). Cache lưu token thật, không đệm; batch được đệm theo tin dài nhất trong batch.
5. *Phân tích tiền xử lý và mốc:* ⛔ **CHƯA CÓ SỐ LIỆU** (T23): mốc không mô hình trên lược đồ v3. Mốc so sánh là Dense cắt đoạn ở Bảng 4.24.

**Bảng 4.26: Phân loại bằng đầu RNN trên `dev` lược đồ v3, một seed; Δ so với trung bình 5 seed Dense cắt đoạn (Bảng 4.24); ngoặc là epoch tốt nhất / số epoch đã chạy**

| Encoder | RNN F1-macro | Δ | RNN F1-macro bỏ lớp "nhóm nghề khác" | MTL RNN F1-macro |
|---|---|---|---|---|
| PhoBERT | 0,6330 (15/27) | +0,013 | 0,6676 | **0,6399** |
| CafeBERT | **0,6406** (19/31) | +0,011 | **0,6688** | 0,6320 |
| XLM-R | 0,6290 (19/31) | +0,012 | 0,6612 | 0,6284 |
| ViSoBERT | 0,6210 (16/28) | +0,040 | 0,6563 | 0,6167 |
| BamiBERT | 0,6402 (24/36) | +0,026 | 0,6664 | 0,6298 |

Đầu RNN cao hơn Dense cắt đoạn ở cả 5 encoder, từ +0,011 đến +0,040. CafeBERT và BamiBERT dẫn đầu, cách nhau 0,0004; với một seed, khoảng cách này không đủ để xếp hạng. ViSoBERT vẫn thấp nhất. Đa nhiệm chỉ giúp PhoBERT (+0,007); với bốn encoder còn lại, MTL RNN thấp hơn RNN đơn nhiệm.

> ⛔ **CHƯA CÓ SỐ LIỆU** (T23.11, T23.11b): `test` và `ext37k` của các run trên.

> **Nguồn số liệu:** `artifacts/dl-{cat,mtl}-{phobert,cafebert,xlmr,visobert,bamibert}-rnn-sal17chunk-s42/metrics.json`; các dòng `*-rnn-sal17chunk-s42` trong [04-results.md](../04-results.md).

---

## 4.4. Kết quả bài toán ước lượng mức lương

**Mô hình nền thứ hai.** Cùng kiến trúc, cùng siêu tham số với §4.3 — khác đúng ba
điểm: đầu ra một giá trị thay vì 16 lớp, mục tiêu là `log1p(salary_mid)`, và vectơ
lấy từ họ `masked` để mô hình không đọc được chính con số lương in trong tin
(quy tắc chống rò rỉ, §3.4).

**Bảng 4.6a: Hồ sơ lần chạy `dl-sal-cpu-0920`**

| Hạng mục | Giá trị |
|---|---|
| Lệnh | `python -m vietjobs.dl.train_dl --task salary --run-id dl-sal-cpu-0920` (biến `PYTHONPATH=src`) |
| Môi trường | Môi trường 2 — Python 3.9.6, `torch` 2.2.2, `transformers` 4.46.3, `numpy` 1.26.4, `pandas` 2.3.3, `scikit-learn` 1.6.1, **`device=cpu`**, macOS arm64 |
| Ngày chạy | 2026-09-20 |
| Hàm mất mát | `SmoothL1Loss` (Huber) trên `log1p(salary_mid)` |
| Bộ mã hoá | `vinai/phobert-base-v2`, **đóng băng**; vectơ nạp lại từ đệm `train`/`dev` họ `masked`, `len256` |
| Cột đọc vào | `job_title_masked_seg` · `description_masked_seg` · `requirements_masked_seg` |
| Kiến trúc đầu ra | LayerNorm → 768→256 → GELU → dropout 0,3 → 256→128 → GELU → dropout → 128→**1** (mất mát Huber trên `log1p`) |
| Siêu tham số | lr 3e-4 · batch 256 · weight decay 0,01 · cắt gradient 1,0 · chuẩn hoá đầu vào · tối đa 40 epoch, dừng sớm sau 8 epoch không cải thiện · hạt giống 42 |
| Dữ liệu | khớp trên `train` 34.354 tin; chấm trên **2.698** tin `dev` có công bố lương; `test` không đụng tới |
| Epoch tốt nhất | 19/27 |

> **Nguồn số liệu:** `artifacts/dl-sal-cpu-0920/config.json`, `artifacts/dl-sal-cpu-0920/env.json`,
> `artifacts/dl-sal-s2/metrics.json`, `data/processed/manifest.json`.

**Bảng 4.6: Kết quả ước lượng mức lương (dev 2.698 tin có nhãn lương)**

| Lần chạy | Phương pháp | MAE (triệu) | RMSE (triệu) | R²(log) |
|---|---|---|---|---|
| *mốc* | đoán trung vị 13,0 cho mọi tin | *5,70* | *10,52* | *−0,059* |
| *trần "biết ngành"* | trung vị của ngành, dùng nhãn thật | *5,57* | *10,33* | *−0,022* |
| `probe-sal-0920` | Ridge trên vectơ PhoBERT | 4,42 | 8,36 | 0,466 |
| **`dl-sal-cpu-0920`** | dense(256), lr 3e-4, chuẩn hoá, SmoothL1Loss | **4,13** | **8,13** | **0,515** |
| `dl-sal-rnn` | Bi-GRU‖Bi-LSTM→CNN (T8), cùng hàm mất mát | **3,92** | 8,14 | **0,562** |

> **Nguồn số liệu:** `artifacts/dl-sal-cpu-0920/metrics.json` và hai dòng
> `dl-sal-cpu-0920` / `probe-sal-0920` trong [04-results.md](../04-results.md); hai mốc
> lấy từ `artifacts/eda/summary.json` (T1.1). RMSE của lần chạy dense lấy từ khoá
> `rmse_trieu` trong `metrics.json`; RMSE hai mốc lấy từ khoá `rmse` trong
> `summary.json`; RMSE của `probe-sal-0920` lấy từ chính dòng log của lần chạy đó.
> Bảng tổng hợp: `data/eda_xlsx/ket_qua_chay.xlsx` sheet `02_Luong` (Rule 13).

**CafeBERT cho bài lương (T8.8, T8.11, 2026-09-28).** CafeBERT 512 token, họ `masked` (tin bị cắt: `dev` 5,7 %, `train` 4,5 %), head Dense cùng cấu hình `dl-sal-cpu-0920`, 5 seed (42–46); PhoBERT Dense cũng chạy đủ 5 seed (`dl-sal-cpu-s4x`). `dev`, 2.698 tin có công bố lương:

| Cấu hình | MAE (triệu) | RMSE | R²log | R²raw | ±20 % |
|---|---|---|---|---|---|
| PhoBERT 256, Dense | 4,143 ± 0,021 | 8,155 | 0,512 | 0,363 | 52,4 % |
| CafeBERT 512, Dense | 4,130 ± 0,022 | 8,237 | 0,513 | 0,350 | 52,0 % |
| CafeBERT 512, + lớp 512 | 4,117 ± 0,048 | 8,203 | 0,519 | 0,355 | 51,8 % |

Ghép theo seed, ΔMAE: CafeBERT − PhoBERT −0,013 (tốt hơn 3/5 seed); + lớp 512 − PhoBERT −0,026 (2/5); + lớp 512 − CafeBERT −0,014 (3/5). Mọi khác biệt nằm trong dải seed (~0,05 triệu) — **không phân biệt được**. Ridge probe trên vector CafeBERT: MAE 4,36 (PhoBERT 4,42). Vì T8.8 không thắng, head rnn trên CafeBERT (T8.9) không chạy.

> **Nguồn số liệu:** `artifacts/dl-sal-cafe-dense-512*/metrics.json`, `artifacts/dl-sal-cpu-{0920,s43..s46}/metrics.json`, `artifacts/embeddings/cafebert-*-masked-len512.json`.

### 4.4.1. Nhận xét

Nhánh hồi quy **vượt mốc 1,57 triệu (−27,5 %)**: R² trên thang logarit đi từ **âm**
lên **0,515**, nghĩa là mô hình đọc được tín hiệu lương từ văn bản mà nhãn ngành nghề
không cung cấp (eta² = 0,032, đo trên tệp gốc).

Tầng dò tuyến tính `probe-sal-0920` đạt R² **0,466**, đã gần bằng mạng dense (0,515) và
rõ ràng vượt mốc: phần lớn tín hiệu lương nằm trong vectơ ở dạng tuyến tính.

RMSE của `dl-sal-cpu-0920` là **8,13 triệu**, gần gấp đôi MAE (4,13). RMSE bình phương sai số,
nên một số ít lỗi rất lớn kéo nó lên. Tách theo mức lương thật trên
`predictions_dev.parquet`: **2.571** tin dưới 30 triệu có RMSE **4,49** (MAE 3,21);
**127** tin từ 30 triệu trở lên (4,7 %) có RMSE **32,43** (MAE 23,13).

### 4.4.2. T8 — head đọc token thay vì vectơ đã gộp

Hai mô hình nền ở Bảng 4.5/4.6 đọc **vectơ đã gộp trung bình**: PhoBERT xuất
`[256, 768]` mỗi tin, cache nén còn `[768]` trước khi vào Dense. T8 thay Dense
bằng `BiGruLstmCnn` (SpatialDropout → Bi-GRU ‖ Bi-LSTM → Conv1d → pooling có
mặt nạ → dense), đọc thẳng `[256, 768]`, giữ thứ tự và phủ định mà phép trung
bình xoá mất — kiến trúc theo Tran–Vo–Luu (2022), `--hidden 100
--conv-channels 50` (1,30 M tham số). Chạy trên GPU Colab T4 vì một epoch quá
chậm để vừa một phiên trên `cpu`/`mps` của máy chính (23 phút và 8,5 phút,
đo được, so với ~4,4 phút trên T4) — nghĩa là **không tái lập được từng chữ
số** như các lần chạy `cpu` ở §4.3.2, cùng lý do `mps` không tái lập được ở đó.

**So cặp trên cùng dòng `dev`, 1.000 mẫu bootstrap** (`evaluate.bootstrap_indices`
+ `paired_delta`, Δ = RNN trừ Dense):

| So sánh | Δ macro-F1 | KTC 95% | P(RNN thắng) | Kết luận |
|---|---|---|---|---|
| `dl-cat-rnn-ce` so `dl-cat-ce-cpu-0920` | +0,0017 | [−0,017, +0,019] | 0,595 | không phân biệt được với nhiễu |
| Cùng cặp, Δ accuracy | +0,0159 | [+0,004, +0,028] | **0,994** | **thật** — nhưng ở acc, không macro-F1 |
| `dl-cat-cafe-dense` so `dl-cat-ce-cpu-0920` (T8.6) | +0,0029 | [−0,011, +0,018] | 0,645 | không phân biệt được với nhiễu |
| `dl-cat-cafe-dense-512` so `dl-cat-ce-cpu-0920` | +0,0045 | [−0,013, +0,024] | 0,677 | không phân biệt được với nhiễu |
| `dl-cat-cafe-dense-512-x512` so `dl-cat-cafe-dense-512` (T8.10) | −0,0147 | [−0,033, +0,003] | 0,046 | một seed; 5 seed cho −0,0029 trung bình, thắng 3/5 → nhiễu khởi tạo (T8.12) |

**Nhiễu theo seed (T8.12, 2026-09-28).** Trên `cpu` cùng seed cho đúng một số, nên nhiễu chỉ đo được bằng cách đổi seed. Mỗi cấu hình chạy 5 seed (42–46), CafeBERT 512, cùng mọi tham số khác:

| Cấu hình | macro-F1 5 seed | trung bình | độ lệch chuẩn | min–max |
|---|---|---|---|---|
| Dense, CE | 0,6077 · 0,6069 · 0,6034 · 0,6010 · 0,5992 | **0,6037** | 0,0037 | 0,5992–0,6077 |
| Dense + lớp 512, CE | 0,5930 · 0,6098 · 0,5999 · 0,6018 · 0,5993 | 0,6008 | 0,0061 | 0,5930–0,6098 |
| Dense, focal (γ=2) | 0,6000 · 0,6038 · 0,5955 · 0,5974 · 0,6020 | 0,5997 | 0,0034 | 0,5955–0,6038 |
| Dense + lớp 512, focal | 0,5969 · 0,5949 · 0,5867 · 0,5961 · 0,5970 | 0,5943 | 0,0043 | 0,5867–0,5970 |

Hiệu ghép theo seed: +512 so CE gốc −0,0029 (thắng 3/5 seed); focal so CE −0,0039 (1/5); focal+512 so focal −0,0054 (0/5). Hai hệ quả: (1) Δ −0,0147 của T8.10 ở seed 42 là **nhiễu khởi tạo**, không phải bằng chứng lớp thêm làm kém — ở seed 43 chính cấu hình đó cao nhất (0,6098); bootstrap trên `dev` không đo được loại nhiễu này. (2) 0,6077 của `dl-cat-cafe-dense-512` là seed tốt nhất trong 5; trung bình 0,6037 gần như trùng PhoBERT Dense 0,6030 (một seed). Chênh giữa các cấu hình nhỏ hơn hoặc ngang dải seed (~0,008), nên không cấu hình nào vượt Dense CE một cách đo được.

**PhoBERT cũng 5 seed (T8.13).** Dense PhoBERT 256 token, seed 42 là `dl-cat-{ce,focal}-cpu-0920`, 43–46 là `dl-cat-{ce,focal}-cpu-s4x`:

| Encoder, loss | trung bình | độ lệch chuẩn |
|---|---|---|
| PhoBERT, CE | 0,6032 | 0,0029 |
| PhoBERT, focal | 0,5978 | 0,0033 |
| CafeBERT 512, CE | 0,6037 | 0,0037 |
| CafeBERT 512, focal | 0,5997 | 0,0034 |

Ghép theo seed: CafeBERT − PhoBERT với CE **+0,0004** (thắng 2/5), với focal +0,0019 (4/5) — hai encoder **không phân biệt được**. Focal − CE trên PhoBERT −0,0054, thua ở cả 5/5 seed; trên CafeBERT −0,0039 (1/5): focal kém CE nhất quán, dù khoảng cách nhỏ.
CafeBERT 512 **thêm lớp 512** so PhoBERT, ghép theo seed: CE 0,6008 so 0,6032 (−0,0025, thắng 2/5); focal 0,5943 so 0,5978 (−0,0035, 2/5) — lớp thêm không kéo CafeBERT vượt PhoBERT.
| `dl-sal-rnn` so `dl-sal-cpu-0920`, Δ MAE | −0,22 triệu | [+0,10, +0,34]* | **1,000** | **thật, −5,1 %** |

*KTC ghi theo chiều Dense − RNN; dương nghĩa RNN tốt hơn.

Phân lớp: macro-F1 gần như đứng yên trong khi accuracy nhích thật — RNN đúng
thêm ở các lớp lớn (8/16 ngành tốt hơn, lớn nhất +0,056 ở `kinh_doanh…`
n=786) mà không đều trên toàn bộ 16 lớp (thua nặng nhất −0,095 ở
`nông_nghiệp…`, n=37 — mẫu quá nhỏ để tin). Đúng như phép dò tuyến tính đã chỉ
ra ở §4.3: phần lớn tín hiệu đã nằm sẵn trong 768 chiều gộp, đọc thêm token
mua được rất ít trên bài phân lớp.

Lương: MAE giảm thật (3,92 so với 4,13 triệu) nhưng RMSE gần như không đổi
(8,14 so với 8,13) vì cải thiện tập trung ở phần thân phân phối — tách theo
mức lương thật: dưới 30 triệu MAE 3,09 so với 3,23 (n=2.571), từ 30 triệu trở
lên MAE 20,63 so với 22,45 nhưng RMSE gần như bằng nhau (31,29 so với 31,46,
n=127). Head đọc token không sửa được vấn đề đuôi phải nêu ở §4.5.2, chỉ khá
hơn ở phần thân.

⛔ **Chưa có số liệu** cho ablation nhánh T8.5 (`--branches gru` / `lstm`
riêng, so với `dl-cat-rnn-ce` 0,6046 cả hai nhánh) — xem `TASKS.md` T8.5.

> **Nguồn số liệu:** `artifacts/dl-cat-rnn-ce/`, `artifacts/dl-cat-rnn-focal/`,
> `artifacts/dl-sal-rnn/metrics.json`, `history.jsonl`, `predictions_dev.parquet`;
> bốn dòng `dl-cat-rnn-*` / `dl-sal-rnn` trong [04-results.md](../04-results.md);
> `data/eda_xlsx/ket_qua_chay.xlsx` sheet `01_Phan_Lop`, `02_Luong` (Rule 13).

---

### 4.4.3. T4.1 — hợp nhất đa nhiệm, trunk dense

**Lần chạy.** `PYTHONPATH=src .venv-dl/bin/python -m vietjobs.dl.train_mtl --encoder cafebert --max-len 512 --alpha-sal α --epochs E --seed S`, `.venv-dl`, `cpu`, 02/10/2026. Đọc `train` (34.354 tin), chấm trên `dev` (3.812 tin cho phân lớp, 2.698 tin có lương cho hồi quy).

**Mô hình.** Vectơ CafeBERT 512 token đã gộp, họ `masked`. Trunk chung LayerNorm → Linear 1024→256 → GELU → Dropout 0,3, hai đầu riêng 256→128→out (kiến trúc ở §3.7.4). Loss `CE + α · SmoothL1`, phần lương chỉ tính trên tin có lương. Mỗi bài chọn best epoch riêng, như khi chạy đơn nhiệm.

**Quét α (seed 42).** Ở α = 1, loss lương chỉ bằng 0,06 lần loss phân lớp tại epoch 9.

**Bảng 4.15: Quét hệ số α của loss lương, trunk dense, seed 42**

| Run | α | macro-F1 | MAE (triệu) |
|---|---|---|---|
| `dl-mtl-cafe512-a1-s42` | 1 | 0,6065 | 4,22 |
| `dl-mtl-cafe512-a5-s42` | 5 | 0,6175 | 4,16 |
| `dl-mtl-cafe512-a10-s42` | 10 | 0,6020 | 4,15 |
| `dl-mtl-cafe512-a20-s42` | 20 | 0,5954 | 4,13 |

Luật chọn đặt trước: MAE thấp nhất trong các α có macro-F1 không kém α = 1 quá 0,003 → α = 5. Chạy lại α = 1 và α = 5 với 3 seed (42–44), trần 80 epoch.

**Bảng 4.16: Trunk dense đa nhiệm so với Dense đơn nhiệm CafeBERT 512, seed 42–44**

| Cấu hình | macro-F1 | MAE (triệu) | Δ macro-F1 ghép seed | Δ MAE ghép seed |
|---|---|---|---|---|
| Đa nhiệm, α = 1 | 0,6056 ± 0,0067 | 4,199 ± 0,023 | −0,0004 (thắng 1/3) | +0,081 (tốt hơn 0/3) |
| Đa nhiệm, α = 5 | 0,6103 ± 0,0085 | 4,146 ± 0,027 | +0,0043 (thắng 2/3) | +0,028 (tốt hơn 1/3) |
| Đơn nhiệm Dense | 0,6060 | 4,118 | — | — |

Với α = 5, phân lớp nhích lên nhưng nằm trong dải seed. Bài lương vẫn kém đơn nhiệm. Trunk dense chung chưa thắng đơn nhiệm ở bài nào một cách phân biệt được với nhiễu.

> ⛔ **CHƯA CÓ SỐ LIỆU** cái giá của việc che trên đầu phân lớp (T4.1).

> **Nguồn số liệu:** `artifacts/dl-mtl-cafe512-a{1,5,10,20}-s42/`, `artifacts/dl-mtl-cafe512-a{1,5}-e80-s{42,43,44}/metrics.json`, `artifacts/dl-{cat,sal}-cafe-dense-512*/metrics.json`, các dòng tương ứng trong `04-results.md`.

### 4.4.4. T12.1 — nối vectơ PhoBERT và CafeBERT (head dense)

**Nguyên tắc.** Hai encoder đông lạnh cho hai vectơ khác nhau về mặt từ vựng; nối chúng là cách rẻ nhất để head thấy cả hai, không cần nhúng lại. **Áp dụng.** Vectơ PhoBERT 256 token (768 chiều, văn bản đã tách từ) và CafeBERT 512 token (1024 chiều, văn bản chưa tách từ) được ghép theo chiều đặc trưng thành 1792 chiều; mọi tham số còn lại như `dl-cat-ce-cpu-0920` và `dl-sal-cpu-0920`, chạy trên `cpu`, seed 42–46, chọn trên `dev`. Bài lương dùng họ `masked` cho cả hai cache. Hai cache được ghép khi sidecar của chúng cùng split, cùng họ và cùng số dòng (`encode.check_same_rows`). **Lý do khác mặc định.** Chỉ đổi đầu vào, không đổi head; kết quả so với hai mốc dense đơn encoder (§4.3, §4.4) theo từng seed.

| Bài toán | Nối PhoBERT ‖ CafeBERT | PhoBERT Dense | CafeBERT Dense |
|---|---|---|---|
| Phân loại, macro-F1 | 0,6107 ± 0,0064 | 0,6032 ± 0,0029 | 0,6037 ± 0,0037 |
| Lương, MAE (triệu) | 4,0652 ± 0,0258 | 4,1430 ± 0,0211 | 4,1302 ± 0,0224 |

Δ ghép theo seed, KTC 95 % bootstrap trên 5 seed (B = 2.000): phân loại so PhoBERT +0,0075 [+0,0008; +0,0142], so CafeBERT +0,0071 [+0,0003; +0,0123]; lương so PhoBERT −0,0778 [−0,1008; −0,0526], so CafeBERT −0,0650 [−0,0884; −0,0464]. **Đọc kết quả.** Với 5 seed, KTC là thô; ở phân loại cận dưới gần 0, nên cải thiện đây là bằng chứng yếu. Ở lương, nối giảm MAE cả 5/5 seed so với hai mốc.

**Hồ sơ lần chạy (Quy tắc 10).**
1. *Đã chạy:* T12.1; `run_id` `dl-cat-concat-cpu-s{42..46}` và `dl-sal-concat-cpu-s{42..46}`; lệnh `PYTHONPATH=src .venv-dl/bin/python -m vietjobs.dl.train_dl --task {category,salary} --loss ce --device cpu --max-len 256 --concat-encoder cafebert --concat-max-len 512 --eval dev --seed S --run-id ...`; ngày 2026-10-15; đọc `train` (34.354 dòng) và chấm `dev` (n = 3.812 phân loại, 2.698 lương).
2. *Mô hình:* head dense 1792 → 256 → 128 → 16 hoặc 1, dropout 0,3, AdamW lr 3e-4, weight decay 0,01, batch 256, clip 1,0, patience 8, tối đa 40 epoch; CE, không cân lớp; chuẩn hoá theo `train`. Epoch tốt nhất: phân loại 7–18 (dừng do patience ở 15–26 epoch); lương 10–21 (dừng ở 18–29 epoch). Họ cache: `raw` cho phân loại, `masked` cho lương, cả hai encoder.
3. *Xử lý dữ liệu:* phân chia v2 (8:2 rồi 9:1, seed 20260826) như §3.2–§3.5; số dòng `train`/`dev` theo manifest; lương dùng cột `*_masked` (Quy tắc 3, xác nhận: `encode.cache_path` cho `salary` trả về `cafebert-*-masked-len512.npy` và `*-masked-len256.npy`, `check_same_rows` từ chối khác họ).
4. *Xử lý tiếng Việt:* PhoBERT 256 như §3.3 (19,8 % tin bị cắt, giữ 91,5 % token; `artifacts/eda/summary.json`); CafeBERT đọc văn bản chưa tách từ, 512 token, cắt 5,7 % `dev` và 4,5 % `train` (sidecar cache, `truncated_frac`).
5. *Phân tích tiền xử lý và mốc:* mốc đa số phân loại macro-F1 0,0214 và mốc trung vị lương MAE 5,70 triệu (trên `dev`, khớp trên `train`, `artifacts/eda/summary.json` khoá `floors`); so với `dl-cat-ce-cpu-0920` và `dl-sal-cpu-0920`.

> ⛔ **CHƯA CÓ SỐ LIỆU** (T12.1): kiểm tra trên `test` — chưa được chạm theo Quy tắc 5.

> **Nguồn số liệu:** `artifacts/dl-{cat,sal}-concat-cpu-s{42..46}/metrics.json`; `artifacts/t121/summary.json` (từ `scripts/t121_concat_stats.py`); các dòng trong [04-results.md](../04-results.md); chi tiết trong [docs/06 §5.8](../06-baseline-dl.md).

### 4.4.5. T17 — đa nhiệm với hàm mất mát gộp từ hai bài đơn nhiệm (trunk dense)

**Nguyên tắc.** Mô hình đa nhiệm chỉ so sánh công bằng với hai bài đơn nhiệm khi hai vế loss của nó đúng là loss của hai bài đó. **Áp dụng.** `loss = CE(cat) + α · SmoothL1(sal)`, α = 5: vế phân lớp dùng trọng số lớp *effective number* (β = 0,999) và label smoothing 0,05; vế lương dùng SmoothL1 β = 0,1 với trọng số mẫu theo mật độ hiệu dụng; đầu vào là vectơ gộp 4 tầng cuối. **Lệch so với mặc định.** Phiên bản trước của `train_mtl.py` dùng trọng số lớp nghịch đảo tần suất và không làm mịn nhãn; các cờ mới mặc định giữ công thức cũ.

**Bảng 4.17: MTL Dense, hàm mất mát gộp mới (`-v2`) so với bản cũ, seed 42**

| Encoder | Dev F1 cũ | **Dev F1 `-v2`** | Dev MAE (triệu) cũ → `-v2` | Test F1 | Test MAE (triệu) | Ext37K F1 | Ext37K MAE (triệu) |
|---|---|---|---|---|---|---|---|
| PhoBERT | 0,5809 | **0,6068** | 4,261 → 4,221 | 0,6061 | 4,373 | 0,5210 | 5,079 |
| CafeBERT | 0,5854 | **0,6190** | 4,128 → 4,122 | 0,6153 | 4,354 | 0,5330 | 5,278 |
| ViSoBERT | 0,5487 | **0,5888** | 4,629 → 4,564 | 0,5931 | 4,724 | 0,4592 | 7,794 |
| XLM-R | 0,5784 | **0,6014** | 4,330 → 4,216 | 0,6011 | 4,392 | 0,5056 | 5,366 |
| BamiBERT | 0,5720 | **0,6086** | 4,268 → 4,265 | 0,6094 | 4,472 | 0,5209 | 6,168 |

**Bảng 4.18: Lương đơn nhiệm, trunk dense, `last4 + cw + β = 0,1`, 5 seed (42–46)**

| Encoder | Dev MAE (triệu) | Test MAE (triệu) | Test R² log | Ext37K MAE (triệu) | Ext37K Spearman |
|---|---|---|---|---|---|
| PhoBERT | 4,208 ± 0,061 | 4,415 ± 0,054 | 0,508 ± 0,011 | 5,068 ± 0,056 | 0,647 ± 0,034 |
| CafeBERT | 4,146 ± 0,038 | 4,375 ± 0,024 | 0,520 ± 0,009 | 5,348 ± 0,163 | 0,582 ± 0,066 |
| ViSoBERT | 4,584 ± 0,027 | 4,706 ± 0,020 | 0,427 ± 0,004 | 5,859 ± 0,379 | 0,454 ± 0,080 |
| XLM-R | 4,301 ± 0,024 | 4,478 ± 0,058 | 0,485 ± 0,013 | 6,467 ± 0,283 | 0,415 ± 0,040 |
| BamiBERT | 4,321 ± 0,039 | 4,481 ± 0,034 | 0,484 ± 0,011 | 5,527 ± 0,143 | 0,564 ± 0,039 |

Nhận xét: macro-F1 trên `dev` của cả năm encoder tăng khi dùng loss mới (+0,023 đến +0,040), MAE lương gần như không đổi; mỗi encoder chỉ một seed nên chưa tách được hiệu ứng khỏi nhiễu giữa các seed. ViSoBERT yếu rõ ở `ext37k`.

**Bảng 4.19: Trunk RNN, hàm mất mát cũ (CE trọng số nghịch đảo tần suất, lớp cuối)**

| Encoder | Dev F1 | Dev MAE (triệu) | Test F1 | Test Acc | Ext37K F1 | Ext37K MAE (triệu) |
|---|---|---|---|---|---|---|
| PhoBERT (256) | 0,6107 | 3,666 | 0,5992 | 0,6316 | ⛔ | ⛔ |
| CafeBERT (512) | 0,6030 | 3,766 | 0,6037 | 0,6404 | 0,5569 | 4,547 |
| ViSoBERT (512) | 0,5990 | 3,903 | 0,5952 | 0,6305 | 0,5536 | 5,217 |

**Bảng 4.20: Trunk RNN, loss gộp mới (`-v2`) so với loss cũ, CafeBERT 512 token**

| Mô hình | Dev F1 | Dev MAE (triệu) | Test F1 | Test Acc | Ext37K F1 | Ext37K MAE (triệu) |
|---|---|---|---|---|---|---|
| Loss cũ | 0,6030 | 3,766 | 0,6037 | 0,6404 | 0,5569 | 4,547 |
| Loss gộp mới `-v2` | 0,6322 | 3,700 | 0,6278 | 0,6682 | 0,6090 | 5,215 |
| PhoBERT 256, loss cũ | 0,6107 | 3,666 | 0,5992 | 0,6316 | ⛔ | ⛔ |
| PhoBERT 256, loss gộp mới `-v2` | 0,6261 | 3,653 | 0,6242 | 0,6659 | 0,5997 | 4,846 |

Run `dl-mtl-caf-rnn-b01-cw-s42-v2`: huấn luyện và chấm trên cùng một máy RTX 4090; dừng sớm ở epoch 42; cổng `check_mtl_dev.py` khớp tuyệt đối. Một seed nên chưa tách được hiệu ứng khỏi nhiễu giữa seed.

> ⛔ **CHƯA CÓ SỐ LIỆU** (T17): XLM-R (`dl-mtl-xlm-rnn-b01-cw-s42-v2`, run bị dừng ở epoch 24, chưa có checkpoint) và BamiBERT trunk RNN với loss gộp mới — chưa chạy xong.

**Hồ sơ lần chạy (Quy tắc 10).**
1. *Đã chạy:* T17, ngày 21/10/2026; `run_id` các run `-v2` ở Bảng 4.17–4.18; lệnh `bash scripts/vast_run_dot20.sh dense` (encode pooled `last4` rồi `train_mtl.py --head dense --last4 --class-weight --cw-mode effective --cw-beta 0.999 --label-smoothing 0.05 --beta-sal 0.1 --alpha-sal 5.0` và `train_dl.py --task salary --head dense --last4 --class-weight --beta-sal 0.1`); Vast.ai, 1× RTX 3090, môi trường `/venv/main` (torch 2.14.1+cu132, transformers 4.46.3); đọc `train`, chọn mô hình trên `dev` (3.812 tin phân lớp, 2.698 tin có lương), chấm `test` (9.541 tin) và `ext37k-sal`.
2. *Mô hình:* trunk dense chung LayerNorm → Linear → GELU → Dropout 0,3, hai đầu 256 → 128 → out (§3.7.4); AdamW lr 3e-4, weight decay 0,01, batch 256, clip 1,0, `patience` 15 (đa nhiệm) hoặc 8 (lương), tối đa 80 hoặc 40 epoch; chuẩn hoá theo `train`.
3. *Xử lý dữ liệu:* phân chia v2 (8:2 rồi 9:1, seed 20260826) như §3.2–§3.5; lương dùng cột `*_masked` (Quy tắc 3); `ext37k-sal` còn 6.111 tin sau khi loại trùng với tập của dự án, trong đó 2.812 tin có nhãn `strict` dùng cho phân lớp.
4. *Xử lý tiếng Việt:* PhoBERT đọc văn bản đã tách từ, 256 token; CafeBERT, ViSoBERT, XLM-R đọc văn bản chưa tách từ, 512 token; BamiBERT 1024 token (§3.3).
5. *Phân tích tiền xử lý và mốc:* mốc đa số phân loại macro-F1 0,0214 và mốc trung vị lương MAE 5,70 triệu (trên `dev`, `artifacts/eda/summary.json` khoá `floors`); các run so với Dense đơn nhiệm ở §4.3 và §4.4.

**Điều kiện chấm.** Mỗi run được huấn luyện và chấm trên cùng một máy; trước khi chấm `test`, `scripts/check_mtl_dev.py` chấm lại `dev` bằng đúng đường chấm và so với `metrics.json` (cả năm MTL Dense khớp tuyệt đối). Một lần chấm đầu ở máy khác máy huấn luyện cho `test` cao hơn `dev` ở mọi mô hình Dense (khoảng 0,03–0,09 macro-F1), tức vectơ lúc chấm không trùng vectơ lúc huấn luyện; các số đó bị loại. Số `test` là test-informed theo ngoại lệ 2026-10-15 của Quy tắc 5.

> **Nguồn số liệu:** `artifacts/dl-mtl-{pho,caf,vis,xlm,bam}-dense-last4-cw-s42{,-v2}/`, `artifacts/dl-sal-{pho,cafe,visobert,xlmr,bamibert}-dense-last4-b01-cw-s{42..46}-v2/`, `artifacts/dl-mtl-{pho,caf,vis}-rnn-b01-cw-s42/`, `artifacts/dl-mtl-caf-rnn-b01-cw-s42-v2/` (`metrics.json`, `metrics_test.json`, `external_37k/metrics.json`); các dòng `-v2` trong [04-results.md](../04-results.md).


### 4.4.6. T23 — ước lượng lương trên lược đồ chia v3 `splits-sal17-11c` (Dense, MTL Dense)

Cùng đợt chạy, cùng dữ liệu và cùng xử lý tiếng Việt như §4.3.3 (mục 1, 3, 4 của hồ sơ lần chạy). Khác ở mô hình: Dense lương dùng SmoothL1 β 0,1 với `--class-weight` như §4.4.5, cùng bộ siêu tham số chung; `run_id` `dl-sal-{enc}-dense-sal17-s{42..46}`. MTL Dense là cùng 25 run ở Bảng 4.22, đọc phần lương. Mốc không mô hình trên lược đồ v3: ⛔ **CHƯA CÓ SỐ LIỆU** (T23).

**Bảng 4.23: Ước lượng lương trên `dev` lược đồ v3, trung bình ± độ lệch chuẩn mẫu trên 5 seed**

| Encoder | Dense MAE (triệu) | Dense RMSE (triệu) | Dense R² log | MTL Dense MAE (triệu) | MTL Dense R² log |
|---|---|---|---|---|---|
| PhoBERT | 4,146 ± 0,031 | 8,031 ± 0,105 | 0,549 ± 0,006 | 4,115 ± 0,032 | 0,560 ± 0,008 |
| CafeBERT | **4,122 ± 0,014** | 8,120 ± 0,057 | **0,555 ± 0,009** | **4,092 ± 0,017** | **0,568 ± 0,008** |
| XLM-R | 4,138 ± 0,028 | 8,209 ± 0,034 | 0,547 ± 0,003 | 4,158 ± 0,009 | 0,548 ± 0,006 |
| ViSoBERT | 4,529 ± 0,035 | 8,513 ± 0,088 | 0,458 ± 0,011 | 4,531 ± 0,055 | 0,458 ± 0,004 |
| BamiBERT | 4,159 ± 0,034 | 8,109 ± 0,133 | 0,550 ± 0,011 | 4,171 ± 0,022 | 0,547 ± 0,006 |

Bốn encoder PhoBERT, CafeBERT, XLM-R, BamiBERT có MAE trong khoảng 4,12–4,16 triệu, chênh nhau cỡ độ lệch chuẩn giữa seed. RMSE thấp nhất thuộc về PhoBERT (8,031). ViSoBERT kém rõ, MAE cao hơn khoảng 0,4 triệu. Đa nhiệm giảm MAE so với Dense đơn nhiệm ở PhoBERT (4,146 → 4,115) và CafeBERT (4,122 → 4,092), nhưng tăng ở XLM-R và BamiBERT.

**Cắt đoạn thay cắt bỏ (T23.5c)** — cùng đợt chạy đối chứng như §4.3.3, `run_id` `dl-{sal,mtl}-{enc}-dense-sal17chunk-s{42..46}`.

**Bảng 4.25: Ước lượng lương trên `dev` lược đồ v3 khi cắt đoạn; Δ là trung bình hiệu số cùng seed so với Bảng 4.23, ngoặc là số seed giảm MAE trên 5**

| Encoder | Dense MAE (triệu) | Δ | Dense R² log | MTL Dense MAE (triệu) | Δ | MTL Dense R² log |
|---|---|---|---|---|---|---|
| PhoBERT | **4,087 ± 0,032** | **−0,059 (5)** | **0,570** | **4,053 ± 0,029** | **−0,062 (5)** | **0,578** |
| CafeBERT | 4,103 ± 0,033 | −0,018 (4) | 0,560 | 4,063 ± 0,015 | −0,029 (5) | 0,575 |
| XLM-R | 4,137 ± 0,035 | −0,001 (3) | 0,550 | 4,139 ± 0,018 | −0,020 (5) | 0,558 |
| ViSoBERT | 4,528 ± 0,024 | −0,001 (1) | 0,455 | 4,509 ± 0,047 | −0,022 (3) | 0,462 |
| BamiBERT | 4,159 ± 0,035 | −0,000 (2) | 0,550 | 4,173 ± 0,023 | +0,002 (1) | 0,547 |

PhoBERT được lợi rõ nhất: MAE giảm khoảng 0,06 triệu ở cả 5 seed, cả Dense lẫn đa nhiệm, và R² log tăng khoảng 0,02. Đây là encoder bị cắt nhiều nhất (Bảng 4.21), và 8 trường thêm nằm đúng ở phần đuôi bị cắt. BamiBERT không đổi, vì gần như không tin nào dài quá 1024 token. Sau khi cắt đoạn, PhoBERT có MAE thấp nhất, nhưng cách CafeBERT 0,016 triệu (Dense) và 0,010 triệu (đa nhiệm), nhỏ hơn độ lệch chuẩn giữa seed. Bảng 4.23 vì vậy đánh giá thấp PhoBERT ở bài lương; so sánh công bằng giữa các encoder nên dùng Bảng 4.24–4.25.

> ⛔ **CHƯA CÓ SỐ LIỆU** (T23.6, T23.6b): `test` và `ext37k` của các run trên.

> **Nguồn số liệu:** `artifacts/dl-{sal,mtl}-{phobert,cafebert,xlmr,visobert,bamibert}-dense-sal17{,chunk}-s{42..46}/metrics.json`; các dòng `*-dense-sal17-*` và `*-dense-sal17chunk-*` trong [04-results.md](../04-results.md).

### 4.4.7. T23 — ước lượng lương bằng đầu RNN trên lược đồ v3 (cắt đoạn)

Cùng đợt chạy, cùng dữ liệu, cùng xử lý tiếng Việt và cùng đầu RNN như §4.3.4. Khác ở hàm mất mát: SmoothL1 β 0,1 với `--class-weight` như §4.4.6; `run_id` `dl-sal-{enc}-rnn-sal17chunk-s42`. MTL RNN là cùng 5 run ở Bảng 4.26, đọc phần lương.

**Bảng 4.27: Ước lượng lương bằng đầu RNN trên `dev` lược đồ v3, một seed; Δ MAE so với trung bình 5 seed Dense cắt đoạn (Bảng 4.25)**

| Encoder | RNN MAE (triệu) | Δ | RNN RMSE (triệu) | RNN R² log | MTL RNN MAE (triệu) | MTL RNN R² log |
|---|---|---|---|---|---|---|
| PhoBERT | **3,540** (75/80) | −0,547 | 7,519 | 0,652 | 3,716 | 0,618 |
| CafeBERT | 3,610 (32/44) | −0,493 | **7,177** | 0,650 | **3,508** | **0,658** |
| XLM-R | 3,556 (75/80) | −0,581 | 7,339 | **0,655** | 3,683 | 0,631 |
| ViSoBERT | 3,715 (79/80) | −0,813 | 7,499 | 0,621 | 3,737 | 0,605 |
| BamiBERT | 3,553 (51/63) | −0,606 | 7,242 | 0,653 | 3,700 | 0,629 |

Đầu RNN giảm MAE 0,49–0,81 triệu so với Dense cắt đoạn ở cả 5 encoder, mức lợi lớn hơn nhiều so với bài phân loại. Đầu RNN đọc vectơ từng token đến hết tin, nên thấy được con số và điều kiện lương nằm ở phần cuối tin, trong khi vectơ gộp trung bình làm nhòe chúng. MAE thấp nhất là MTL RNN CafeBERT (3,508 triệu); ở bốn encoder còn lại, đa nhiệm cho MAE cao hơn đơn nhiệm. Ba run PhoBERT, XLM-R, ViSoBERT đạt tốt nhất ở epoch 75–79 trên trần 80, nên con số của chúng có thể còn giảm khi nới trần epoch. Lần chạy RNN lương CafeBERT đầu tiên dừng ở epoch 53 khi desktop khởi động lại (tốt nhất epoch 52, MAE 3,568) và không để lại `best.pt`; bảng ghi lần chạy lại từ đầu.

> ⛔ **CHƯA CÓ SỐ LIỆU** (T23.11, T23.11b): `test` và `ext37k` của các run trên.

> **Nguồn số liệu:** `artifacts/dl-{sal,mtl}-{phobert,cafebert,xlmr,visobert,bamibert}-rnn-sal17chunk-s42/metrics.json`; các dòng `*-rnn-sal17chunk-s42` trong [04-results.md](../04-results.md); run chết: `logs/desktop/dl-sal-cafebert-rnn-sal17chunk-s42-chet-0445.txt`.

## 4.5. Phân tích lỗi

### 4.5.1. Lỗi của bài toán phân loại

Phạm vi: mô hình khớp trên `train`, chấm trên `dev` (3.812 tin, lược đồ v2). Không
huấn luyện lại: `scripts/analyze_errors.py` đọc `predictions_dev.parquet` của ba run
`dl-cat-ce-cpu-0920` (Dense, CE), `dl-cat-focal-cpu-0920` (Dense, focal γ=2) và
`dl-cat-rnn-focal` (BiGRU-LSTM-CNN, focal γ=2). Xác suất của run Dense CE được tính
lại từ `best.pt` + `scaler.npz` trên vectơ `dev` đã lưu; argmax khớp 100 % nhãn đã
lưu, macro-F1 tính lại đúng 0,6030.

**Bảng 4.13: F1 từng lớp của `dl-cat-ce-cpu-0920` (dev, lược đồ v2)**

| Lớp | Support | F1 |
|---|---|---|
| `tài_chính_kế_toán_ngân_hàng_bảo_hiểm` | 373 | 0,838 |
| `công_nghệ_thông_tin_kỹ_thuật_số` | 219 | 0,793 |
| `marketing_truyền_thông_quảng_cáo_nội_dung` | 402 | 0,771 |
| `logistics_vận_tải_chuỗi_cung_ứng` | 155 | 0,724 |
| `nhân_sự_hành_chính_pháp_chế_tư_vấn` | 233 | 0,707 |
| `giáo_dục_đào_tạo_nghiên_cứu` | 131 | 0,705 |
| `y_tế_dược_chăm_sóc_sức_khỏe_công_nghệ_sinh_học` | 47 | 0,688 |
| `sản_xuất_lao_động_phổ_thông_cơ_khí` | 417 | 0,639 |
| `ngôn_ngữ_dịch_thuật` | 32 | 0,636 |
| `nông_nghiệp_năng_lượng_môi_trường` | 37 | 0,576 |
| `kinh_doanh_bán_hàng_chăm_sóc_khách_hàng` | 786 | 0,567 |
| `xây_dựng_kiến_trúc_bất_động_sản` | 141 | 0,551 |
| `du_lịch_nhà_hàng_khách_sạn_dịch_vụ` | 443 | 0,548 |
| `thiết_kế_nghệ_thuật_giải_trí_truyền_hình_báo_chí` | 268 | 0,482 |
| `kỹ_thuật_điện_điện_tử_viễn_thông` | 103 | 0,424 |
| `nhóm_nghề_khác` | 25 | 0,000 |

**Bảng 4.14: Năm cặp nhầm lớn nhất của `dl-cat-ce-cpu-0920`** (% = trên số tin của lớp thật)

| Nhãn thật → dự đoán | Số tin | % lớp thật |
|---|---|---|
| `du_lịch_nhà_hàng…` → `kinh_doanh_bán_hàng…` | 132 | 29,8 % |
| `kinh_doanh_bán_hàng…` → `du_lịch_nhà_hàng…` | 75 | 9,5 % |
| `thiết_kế_nghệ_thuật…` → `xây_dựng_kiến_trúc…` | 62 | 23,1 % |
| `thiết_kế_nghệ_thuật…` → `marketing_truyền_thông…` | 57 | 21,3 % |
| `du_lịch_nhà_hàng…` → `sản_xuất_lao_động…` | 51 | 11,5 % |

Hình ma trận đầy đủ: `docs/figures/cat-confusion-v2.png`. Năm cặp này giữ nguyên
thứ tự ở cả hai run focal (Dense và RNN), với số tin chênh không quá 16 — nhầm lẫn
nằm ở dữ liệu, không ở head hay hàm mất mát. Cặp `du_lịch` ↔ `kinh_doanh` nhầm theo
**cả hai chiều** (132 + 75 tin). `kỹ_thuật_điện` bị đoán thành `sản_xuất` 30 % số tin.
`nhóm_nghề_khác` không có tin nào đoán đúng; 40 % số tin của lớp này bị đoán là
`sản_xuất`.

**Lỗi chung giữa ba run.** 2.113 tin cả ba đều đúng; **984** tin (25,8 %) cả ba
đều sai; 715 tin chỉ một hoặc hai run sai. Phần lớn lỗi là cùng một tập tin, bất kể
head hay hàm mất mát.

> **Nguồn số liệu:** `artifacts/eda/errors-v2.json` (sinh bởi
> `PYTHONPATH=src .venv-dl/bin/python scripts/analyze_errors.py`, 2026-09-24), đọc từ
> `artifacts/{dl-cat-ce-cpu-0920,dl-cat-focal-cpu-0920,dl-cat-rnn-focal}/predictions_dev.parquet`.

### 4.5.2. Lỗi của bài toán hồi quy

**Nguyên lý.** Huber phạt đoán thấp và đoán cao như nhau. Với nhãn lệch phải mạnh (skew 11,9 trên tệp gốc 47.707 tin, 0,10 sau `log1p`; `artifacts/eda/summary.json`), mô hình học được hướng về phần giữa, và các tin lương cao bị đoán thấp có hệ thống. Hàm mất mát bất đối xứng — quantile (pinball) với trọng số τ cho đoán thấp và 1 − τ cho đoán cao, hoặc Huber nhân 2τ / 2(1 − τ) — là cách trực tiếp để đẩy dự đoán lên.

**Áp dụng ở đây (T2.1, 2026-10-17).** Lệnh: `PYTHONPATH=src .venv-dl/bin/python -m vietjobs.dl.train_dl --task salary --encoder cafebert --max-len 512 --device cpu --loss {quantile,ahuber} --tau τ --seed s`, môi trường `.venv-dl`, `cpu`. Đọc `train`, chấm `dev` (2.698 tin có công khai lương; 127 tin ≥ 30 triệu), họ vectơ `masked` (Quy tắc 3). Head Dense h = 256, lr 3e-4, patience 8, như `dl-sal-cafe-dense-512`; chỉ hàm mất mát khác. Ba seed 42–44 cho mỗi cấu hình; mốc là chính Dense Huber trên cùng ba seed. Luật chọn đặt trước khi đọc kết quả: giữ cấu hình làm MAE ≥ 30 tr giảm và MAE toàn bộ tăng không quá 0,05 triệu so với 4,130 — đúng dải nhiễu seed đo ở T8.8.

**Bảng 4.6b: Sai số tách theo ngưỡng 30 triệu (dev, trung bình 3 seed, triệu đồng)**

| Hàm mất mát | MAE toàn bộ (± sd) | MAE < 30 tr | RMSE < 30 tr | MAE ≥ 30 tr | RMSE ≥ 30 tr | Dự đoán TB nhóm ≥ 30 tr | Dự đoán lớn nhất |
|---|---|---|---|---|---|---|---|
| Huber (gốc) | **4,118** ± 0,021 | 3,22 | 4,45 | 22,25 | 32,16 | 24,7 | 44,9 |
| quantile τ = 0,5 | **4,082** ± 0,007 | 3,16 | 4,42 | 22,66 | 32,53 | 24,4 | 43,5 |
| quantile τ = 0,7 | 4,627 ± 0,151 | 3,92 | 5,33 | 18,97 | 29,30 | 28,9 | 59,8 |
| quantile τ = 0,9 | 8,534 ± 0,560 | 8,15 | 10,70 | **16,38** | **25,17** | 41,7 | 136,1 |
| Huber bất đối xứng τ = 0,7 | 4,353 ± 0,073 | 3,56 | 4,93 | 20,44 | 30,27 | 27,2 | 62,1 |
| Huber bất đối xứng τ = 0,9 | 5,920 ± 0,297 | 5,38 | 7,56 | 16,86 | 26,08 | 35,0 | 106,2 |

**Vì sao không đổi mặc định.** Không cấu hình nào đạt luật chọn. τ = 0,5 giữ MAE toàn bộ (4,082) nhưng đuôi không giảm (22,66 so 22,25). Mọi τ > 0,5 kéo đuôi xuống — tốt nhất 16,38 ở quantile τ = 0,9 — nhưng MAE của 2.571 tin < 30 triệu tăng từ 3,22 lên 3,56–8,15, nên MAE toàn bộ lên 4,35–8,53. Đó là một đánh đổi giữa phần giữa và đuôi, không phải một cải thiện; Huber được giữ làm mặc định. Một giới hạn: epoch tốt nhất được chọn theo MAE toàn bộ trên `dev`, đúng tiêu chí mà các τ cao bị phạt.

> **Nguồn số liệu:** `artifacts/dl-sal-cafe-dense-512{,-s43,-s44}/` và `artifacts/dl-sal-cafe-dense-512-{q50,q70,q90,ah70,ah90}-s{42,43,44}/` — `predictions_dev.parquet` (bảng tách ngưỡng) và `metrics.json`; 15 dòng tương ứng trong `04-results.md`.

---

## 4.6. Lần chạy thất bại đầu tiên — giữ lại làm bằng chứng

Hai lần chạy đầu (`dl-cat-h256`, `dl-cat-h256-cw`, đo trên lược đồ chia cũ trước
2026-09-09) cho macro-F1 **0,042** — thấp hơn
cả việc thay vectơ PhoBERT bằng số ngẫu nhiên. Tệp `history.jsonl` cho biết lý do
trong bốn dòng:

```
epoch 1  loss 2.63     val_macro_f1 0.028
epoch 2  loss 2.57     val_macro_f1 0.033
epoch 3  loss 2.65     val_macro_f1 0.042
epoch 4  loss 321.6    val_macro_f1 0.011   ← nổ
epoch 5  loss 1941.8   val_macro_f1 0.019
```

Vòng huấn luyện **phân kỳ ở epoch 4**. Hai nguyên nhân, cả hai đều đo được:

1. **Vectơ PhoBERT dị hướng.** Cosin giữa hai tin bất kỳ có trung vị **0,896**
   (p05 = 0,838 · p95 = 0,943) — mọi tin nằm trong một hình nón hẹp. `LayerNorm`
   chuẩn hoá theo từng mẫu nên không gỡ được hướng chung đó.
2. **lr 1e-3 quá lớn** với loại đầu vào như vậy, lại không có cắt gradient.

Cách sửa: chuẩn hoá theo từng chiều bằng thống kê của `train` (lưu thành `scaler.npz`
cạnh mô hình, vì đường suy luận phải dùng đúng những con số đó), cắt chuẩn gradient ở
1,0, hạ lr xuống 3e-4 — cấu hình của `dl-cat-ce-cpu-0920` (macro-F1 **0,6030**, §4.3).

**Bài học đáng giá hơn con số:** chính tầng dò tuyến tính — hồi quy logistic trên
cùng bộ vectơ — là thứ phân biệt được "đặc trưng tồi" với "đầu mô hình
hỏng". Một mô hình tuyến tính có nghiệm lồi và không có tốc độ học để chỉnh sai; nếu
nó đạt gần 0,59 thì vấn đề chắc chắn không nằm ở đặc trưng. Đây là lý do tầng mốc thứ hai
ở §4.2 tồn tại.

---

## 4.7. Tổng hợp: đối chiếu kết quả với mốc

**Bảng 4.7: Tổng hợp đối chiếu (dev)**

| Bài toán | Mốc ngây thơ | Mốc dò tuyến tính | Dense | Bi-GRU‖Bi-LSTM→CNN (T8) | Kết luận |
|---|---|---|---|---|---|
| Phân loại (macro-F1) | 0,0214 | 0,5898 | 0,6030 | **0,6046** | RNN không phân biệt được với Dense (P=0,595, bootstrap ghép cặp) |
| Phân loại (F1 có trọng số) | 0,0705 | 0,6271 | 0,6413 | **0,6567** | |
| Phân loại (accuracy) | 0,2062 | 0,6388 | 0,6501 | **0,6655** | RNN hơn Dense thật (P=0,994) — ở các lớp lớn, không đều trên 16 lớp |
| Lương (MAE, triệu) | 5,70 | 4,42 | 4,13 | **3,92** | RNN hơn Dense thật (P=1,000), **−31,2 % so mốc ngây thơ** |
| Lương (RMSE, triệu) | 10,52 | 8,36 | 8,13 | 8,14 | RNN không phân biệt được với Dense — cải thiện chỉ ở phần thân, không ở đuôi |
| Lương (R² log) | −0,059 | 0,466 | 0,515 | **0,562** | |

> **Nguồn số liệu:** các dòng `*-cpu-0920`, `probe-*-0920`, `dl-cat-rnn-*`, `dl-sal-rnn`
> trong [04-results.md](../04-results.md) · [06-baseline-dl.md](../06-baseline-dl.md) §5.1,
> §5.2, §5.6 (số bootstrap) · `artifacts/eda/summary.json` khoá `floors`.

---

## 4.8. Đánh giá chéo trên tập dữ liệu ngoài

> ⛔ **Số tham khảo** — bảng ánh xạ 60 → 16 còn ở trạng thái `draft` (T7.1, T7.4).

Mọi kết quả ở §4.3 đều đo trên tập `dev` chia ra từ cùng một bộ dữ liệu với tập
huấn luyện. Chúng chưa trả lời được câu hỏi: mô hình học được *nghề*, hay học
*cách viết* của các tin trong `VietJobs.csv`? Để trả lời, mô hình `dl-cat-s2` được
chấm trên **VietJobs-37K** — bộ 37.274 tin tuyển dụng tiếng Việt do một nhóm khác
thu thập (1/2025 – 4/2026), gán nhãn theo hệ 60 nhãn đa nhãn, kèm 1.000 tin
(Gold-1000) do người soát lại. Không có tin nào của bộ này được dùng để huấn luyện
hay chọn mô hình.

Ba bước chuẩn bị, chi tiết ở [10-danh-gia-ngoai.md](../10-danh-gia-ngoai.md):

1. **Khử tin trùng** với ba tập chia của ta: cùng tiêu đề (đã gập dấu) và Jaccard
   tập từ của mô tả ≥ 0,5. Loại 19 / 1.000 tin Gold (1,9 %) và 69 / 3.778 tin test
   (1,83 %).
2. **Ánh xạ 60 nhãn về 16 lớp**; bốn nhãn không ánh xạ được (chức danh quản lý,
   thư viện, NGO) bị loại.
3. **Hai quy ước chấm**: *strict* chỉ trên tin có đúng một nhãn gốc (chấm như
   bình thường, kèm khoảng tin cậy bootstrap 1.000 lần); *lenient* trên mọi tin,
   tính đúng nếu lớp dự đoán thuộc tập lớp đích.

**Bảng 4.8: Mô hình `dl-cat-s2` trên VietJobs-37K, sau khử trùng và ánh xạ**

| Tập | n chấm | strict n | strict macro-F1 [KTC 95 %] | strict F1 | strict acc | lenient trúng |
|---|---|---|---|---|---|---|
| Gold-1000 (người soát) | 977 | 529 | **0,3977** [0,353; 0,443] | 0,5094 | 0,5104 | 0,6080 |
| test 37K (nhãn máy) | 3.687 | 2.053 | 0,4525 [0,421; 0,479] | 0,5393 | 0,5329 | 0,6138 |
| *`dev` nội bộ (§4.3, đối chiếu)* | 3.812 | 3.812 | *0,6025* | *0,6423* | *0,6511* | — |

Nhận xét:

- Mô hình **có tổng quát hóa** sang dữ liệu của người khác, nhưng mất **0,205**
  macro-F1 trên Gold — gấp gần năm lần bề rộng khoảng tin cậy. Top-3 giữ được tốt
  hơn (0,93 → 0,82): nghề đúng vẫn thường nằm trong ba lựa chọn đầu.
- Điểm trên nhãn máy (0,453) **cao hơn** trên nhãn người (0,398): nhãn máy của bộ
  ngoài được gán bằng từ khóa, mô hình của ta cũng dựa nhiều vào từ vựng, nên hai
  bên đồng ý với nhau hơn là với người soát. Đó là lý do lấy Gold làm số chính.
- Phân bố lớp dự đoán lệch rõ: 28,3 % tin Gold bị gán vào lớp nhân sự – hành chính,
  còn lớp công nghệ thông tin chỉ được dự đoán 5 lần dù Gold có ít nhất 67 tin
  CNTT.

Giới hạn phải nói rõ: nhãn của bộ ngoài (trừ Gold) là nhãn máy; bảng ánh xạ do
nhóm tự xây; bộ ngoài **không có trường lương**, nên mục này chỉ đánh giá bài phân
loại.

> **Nguồn số liệu:** hai dòng `dl-cat-s2-ext37k-gold` và `dl-cat-s2-ext37k-test`
> trong [04-results.md](../04-results.md) ·
> `artifacts/dl-cat-s2/external_37k/{gold,test}/metrics.json` và `dedup_report.json` ·
> [10-danh-gia-ngoai.md](../10-danh-gia-ngoai.md).

---

[← Chương 3](04-chuong-3-phuong-phap.md) · [Chương 5 →](06-chuong-5-he-thong.md)
