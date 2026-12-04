[← Tổng quan](00-tong-quan.md) · [← Phân tích dữ liệu](05-phan-tich-du-lieu.md) · [Bài toán lương →](07-bai-toan-luong.md)

# Baseline học sâu — PhoBERT đóng băng + dense

Hai bài toán, hai mạng riêng biệt.

---

## 1. Kiến trúc

```mermaid
%%{init:{'theme':'base','themeVariables':{
  'primaryColor':'#EFF3F1','primaryTextColor':'#141F1D','primaryBorderColor':'#54625E',
  'lineColor':'#54625E','fontSize':'13px','fontFamily':'Be Vietnam Pro, Segoe UI, sans-serif',
  'clusterBkg':'#FFFFFF','clusterBorder':'#C3CFCB','edgeLabelBackground':'#FFFFFF',
  'secondaryColor':'#FFFFFF','tertiaryColor':'#FFFFFF','mainBkg':'#FFFFFF',
  'nodeTextColor':'#141F1D','titleColor':'#141F1D'}}}%%
flowchart LR
    classDef default fill:#FFFFFF,stroke:#54625E,stroke-width:1.5px,color:#141F1D
    T["<b>tin tuyển dụng</b><br/>tiêu đề . mô tả . yêu cầu<br/>đã tách từ"]
    P["<b>PhoBERT-base-v2</b><br/>135 triệu tham số<br/><i>đóng băng</i> · 256 token<br/>mean pooling → 768 chiều"]
    CR[".npy họ <b>raw</b>"]
    CM[".npy họ <b>masked</b>"]
    DA["<b>dense</b> (mạng phân loại)<br/>LayerNorm → 768→256 → GELU<br/>→ dropout → 256→128 → GELU"]
    DB["<b>dense</b> (mạng lương)<br/>LayerNorm → 768→256 → GELU<br/>→ dropout → 256→128 → GELU"]
    A["<b>head A</b><br/>128 → 16 lớp<br/>cross-entropy"]
    B["<b>head B</b><br/>128 → 1<br/>huber trên log1p"]

    T --> P
    P -->|"cột raw"| CR --> DA --> A
    P -->|"cột *_masked"| CM --> DB --> B

    classDef frozen fill:#EFF3F1,stroke:#54625E,stroke-width:1.5px
    class P,CR,CM frozen
```

**Head A và head B sống trong hai mạng khác nhau**, mỗi mạng có khối dense và
bộ đệm vector riêng: phân loại đọc họ `raw`, lương đọc họ `masked`.

## 2. Năm quyết định, và lý do đo được cho mỗi quyết định

| Quyết định | Lý do |
|---|---|
| **Đóng băng PhoBERT** | Vector tính một lần rồi lưu đệm, mọi lần huấn luyện dense đọc lại. Nếu bản đóng băng không vượt nổi sàn và probe tuyến tính, lỗi nhiều khả năng nằm ở đường dữ liệu — phát hiện ở đây rẻ hơn nhiều |
| **Đầu vào đã tách từ** | PhoBERT được tiền huấn luyện trên văn bản đã tách từ ("nhân_viên kinh_doanh"). Đưa vào văn bản chưa tách từ nghĩa là đưa sai phân phối ngay từ lớp đầu tiên |
| **Mean pooling, không dùng vector `<s>`** | Khi không tinh chỉnh, vector `<s>` của PhoBERT chưa từng được huấn luyện cho bất kỳ tác vụ nào; lấy trung bình các token giữ lại nhiều tín hiệu từ vựng hơn |
| **Cache vector vào `.npy`** | Trọng số đóng băng ⇒ các vector không đổi giữa các epoch. Nhúng 34.354 tin `train` chạy một lần (T1.2); mọi lần huấn luyện sau đọc lại cache. Từ 2026-09-17, mỗi file `.npy` có một sidecar `.json` cùng tên ghi lớp tokenizer (`use_fast=False`), `max_len`, cột nguồn và số dòng — bằng chứng để so hai cache, không phải bắt buộc để đọc lại vector |
| **Dùng Huber cho hồi quy, không dùng MSE** | Lương lệch phải mạnh (skew **11,90**, tối đa 500 triệu trên file gốc — [05 §4](05-phan-tich-du-lieu.md#4-phân-phối-lương--đuôi-dài-và-đó-là-lý-do-dùng-log1p)). MSE để cho một nhúm giá trị ngoại lai kéo lệch toàn bộ gradient |

Hai họ cache được tách riêng — `raw` cho phân lớp, `masked` cho lương. Đó
không phải là chi tiết cài đặt: trộn hai file này là một **rò rỉ (leak) lương
âm thầm**, một mô hình đọc chính đáp án của mình.
[`dl/text.py`](../src/vietjobs/dl/text.py) đi qua
`features.resolve_column` — cổng duy nhất quyết định cột, và
[`tests/test_dl_text.py`](../tests/test_dl_text.py) canh giữ điều đó.

## 3. Các ngưỡng cần vượt qua

| Bài toán | Ngưỡng | Nguồn |
|---|---|---|
| Phân lớp — sàn tuyệt đối | dev macro-F1 **0,0214** (luôn dự đoán lớp lớn nhất) | [05 §7](05-phan-tich-du-lieu.md#7-ngưỡng-sàn--các-con-số-quyết-định-khớp-trên-train-chấm-điểm-trên-dev) |
| Phân lớp — **ngưỡng thật** | dev macro-F1 **0,5898** (probe tuyến tính trên chính bộ vector) | dòng `probe-cat-0920` trong [04-results.md](04-results.md) |
| Lương — **ngưỡng thật** | dev MAE **5,70 triệu** (dự đoán trung vị, 13,0, cho tất cả) | [05 §7](05-phan-tich-du-lieu.md#7-ngưỡng-sàn--các-con-số-quyết-định-khớp-trên-train-chấm-điểm-trên-dev) |
| Lương — trần "biết ngành" | dev MAE **5,57 triệu** (khi biết nhãn ngành thật) | như trên |

Con số cuối cùng gây ấn tượng nhất: nhãn ngành **gần như không nói lên điều gì
về lương** (eta² = 0,032). Nếu head hồi quy chỉ đạt mức 5,70 triệu, nó chưa
học được gì từ văn bản cả — nó chỉ đang dự đoán trung vị bằng một đường vòng.

## 4. Cách chạy

```bash
# 1. nhúng (embed) một lần cho mỗi họ cột (~20 phút cho mỗi 33 nghìn tin trên CPU)
PYTHONPATH=src .venv-dl/bin/python -m vietjobs.dl.encode --task category --splits train dev
PYTHONPATH=src .venv-dl/bin/python -m vietjobs.dl.encode --task salary   --splits train dev

# 2. huấn luyện phần dense (vài giây mỗi epoch)
PYTHONPATH=src .venv-dl/bin/python -m vietjobs.dl.train_dl --task category --class-weight
PYTHONPATH=src .venv-dl/bin/python -m vietjobs.dl.train_dl --task salary
```

Môi trường được tách riêng — lý do và cách thiết lập nằm trong
[`requirements-dl.txt`](../requirements-dl.txt).

Mỗi lượt chạy ghi ra `artifacts/<run_id>/` chứa `config.json`, `env.json`,
`history.jsonl` (mỗi dòng một epoch), `metrics.json`, `best.pt`,
`predictions_dev.parquet`, và **một** dòng trong [04-results.md](04-results.md).
Chi tiết ở [03-protocol.md §3b](03-protocol.md#3b-học-sâu-ghi-thêm-những-gì).

## 5. Kết quả

Lược đồ chia tách đổi vào ngày 2026-09-09 (`train:test` = 8:2, sau đó
`train:dev` = 9:1 → 34.354 / 3.812 / 9.541). **Các con số đo trước ngày đó
không so sánh được với các con số đo sau đó**, nên mỗi bảng dưới đây ghi rõ nó
thuộc lược đồ nào. Lược đồ v2 tính điểm trên `dev` (3.812 tin cho phân lớp);
lược đồ v1 tính điểm trên tập khi đó gọi là `val` (7.159 tin cho phân lớp;
5.095 cho hồi quy). Mỗi dòng đều có `run_id` trong [04-results.md](04-results.md)
và một thư mục `artifacts/<run_id>/`.

### 5.1 Phân lớp nghề nghiệp

**Lược đồ chia tách v2 — tính điểm trên `dev`, 3.812 tin.** Đây là các con số
hiện tại.

| Run | Cấu hình | macro-F1 | F1 | acc | epoch tốt nhất |
|---|---|---|---|---|---|
| *sàn* | luôn dự đoán lớp đa số | *0,0214* | *0,0705* | *0,2062* | — |
| `probe-cat-0920` | LogReg trên **cùng** bộ vector | 0,5898 | 0,6271 | 0,6388 | — |
| **`dl-cat-ce-cpu-0920`** | Dense, CrossEntropyLoss, lr 3e-4 + clipping + chuẩn hóa | **0,6030** | **0,6413** | 0,6501 | 11/19 |
| `dl-cat-focal-cpu-0920` | Dense, focal loss (γ=2) | 0,5972 | 0,6343 | 0,6427 | 11/19 |
| `dl-cat-rnn-ce` | Bi-GRU‖Bi-LSTM→CNN (T8, GPU) | 0,6046 | 0,6567 | 0,6655 | 8/16 |
| `dl-cat-rnn-focal` | như trên, focal loss (γ=2) | 0,6033 | 0,6451 | 0,6529 | 9/17 |
| `probe-cafebert-cat` | LogReg trên vector **CafeBERT** (T8.6, 1024 chiều, 256 token) | 0,5999 | 0,6371 | 0,6461 | — |
| `dl-cat-cafe-dense` | Dense như `dl-cat-ce-cpu-0920`, encoder **CafeBERT**, 256 token | 0,6058 | 0,6491 | 0,6571 | 13/21 |
| `probe-cafebert-cat-512` | LogReg trên vector CafeBERT, 512 token | 0,6006 | 0,6326 | 0,6422 | — |
| `dl-cat-cafe-dense-512` | Dense, encoder CafeBERT, 512 token | 0,6077 | 0,6426 | 0,6495 | 24/32 |
| `dl-cat-cafe-dense-512-x512` | như trên + một lớp ẩn 512 (`--pre-hidden 512`, 1024→512→256→128→16, T8.10) | 0,5930 | 0,6389 | 0,6445 | 5/13 |

**Đổi encoder (T8.6).** `uitnlp/CafeBERT` (XLM-R-large) đóng băng thay PhoBERT; split, head,
siêu tham số và `cpu` giữ nguyên. CafeBERT đọc văn bản **chưa tách từ** (tokenizer
SentencePiece). Cùng một tin nó sinh nhiều token hơn PhoBERT (trung vị 257 so 185 trên
`dev`), nên ở 256 token có 50,3 % tin `dev` bị cắt (PhoBERT 22,4 %); ở 512, giới hạn của
XLM-R, còn 5,7 %. So cặp bootstrap với `dl-cat-ce-cpu-0920`: 256 token Δ +0,0029,
KTC 95 % [−0,011, +0,018], P=0,645; 512 token Δ +0,0045, KTC [−0,013, +0,024], P=0,677 —
**cả hai không phân biệt được với nhiễu**. Vì vậy head rnn trên CafeBERT (T8.7) không chạy.

**Thêm một lớp ẩn (T8.10).** `--pre-hidden 512` chèn lớp 1024→512 trước head hai lớp; tham số head tăng từ khoảng 0,30 M lên 0,69 M, mọi thứ khác giữ nguyên. macro-F1 giảm còn 0,5930; so cặp với `dl-cat-cafe-dense-512`: Δ −0,0147, KTC 95 % [−0,033, +0,003], P(sâu hơn thắng)=0,046. Epoch tốt nhất lùi từ 24 về 5: loss train vẫn giảm (1,192 → 1,041 từ epoch 5 đến 13) trong khi macro-F1 `dev` đi ngang ~0,59 — mạng sâu hơn quá khớp sớm hơn, đúng như docstring `DenseHead` giả định. `f1_macro_no_junk` 0,6354 so 0,6458. *Kết luận này bị T8.12 bác bỏ — xem ngay dưới.*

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

> **Nguồn số liệu:** `artifacts/dl-cat-cafe-dense{,-512}/metrics.json`, các dòng
> `dl-cat-cafe-dense*`, `probe-cafebert-cat*` trong `04-results.md`,
> `artifacts/embeddings/cafebert-*-len{256,512}.json` (`truncated_frac`).

Ba lần chạy này đo trên `cpu` và **tái lập được từng chữ số** — xem §5.5 về lý
do điều đó không hiển nhiên. `F1` là F1 trung bình có trọng số theo số mẫu mỗi
lớp; `macro-F1` cho mọi lớp trọng số bằng nhau và vẫn là chỉ số dùng để chọn
mô hình.

`f1_macro_no_junk` — macro-F1 khi loại `nhóm_nghề_khác` — là **0,6458** đối với
`dl-cat-ce-cpu-0920` và 0,6395 đối với `dl-cat-focal-cpu-0920`. Riêng lớp 25
mẫu đó làm con số đầu bảng mất 0,043.

Head dense chỉ đạt hơn **0,0132** macro-F1 so với probe tuyến tính trên cùng
bộ vector (0,6030 so với 0,5898). Phần lớn tín hiệu mà một mô hình tuyến tính
trích được, head phi tuyến cũng trích được; dung lượng thêm vào chỉ mua được
một biên độ nhỏ, ổn định, chứ không phải một chế độ khác.

**Focal loss thua CrossEntropy 0,0058 macro-F1** (0,5972 so với 0,6030).
`FocalLoss` trong `dl/focal_loss.py` (bản itakurah/focal-loss-pytorch) nhân cross-entropy từng mẫu với `(1-p_t)^γ` —
cân theo *độ khó* của mẫu thay vì *độ hiếm* của lớp, tức là đúng thứ được kỳ
vọng sẽ giúp trên bộ dữ liệu lệch 27:1. Nó không giúp. Khoảng cách 0,0058 lớn
hơn biên nhiễu 0,003 đo ở §5.5 nên đây là kết luận thật, không phải dao động.

**Lược đồ chia tách v1 — tính điểm trên `val`, 7.159 tin. Dữ liệu lịch sử,
không so sánh được với bảng trên.**

| Run | Cấu hình | macro-F1 | acc | epoch tốt nhất |
|---|---|---|---|---|
| `dl-cat-h256` | lr 1e-3 · không chuẩn hóa · không clip gradient | **0,0420** | 0,2127 | 3/11 — **phân kỳ** |
| `dl-cat-h256-cw` | như trên + trọng số theo lớp | 0,0747 | 0,1904 | 3/11 — **phân kỳ** |
| `probe-cat` | LogReg trên **cùng** bộ vector | 0,5867 | 0,6423 | — |
| `dl-cat-v2-nostd` | lr 3e-4 + clipping · không chuẩn hóa | 0,5934 | 0,6466 | 31/39 |
| **`dl-cat-v2`** | lr 3e-4 + clipping + chuẩn hóa | **0,5987** | 0,6493 | 14/22 |
| `dl-cat-v2-cw` | như trên + trọng số theo lớp | 0,5637 | 0,5913 | 6/14 |

`--class-weight` là một **sự đánh đổi, không phải một cải thiện**: macro-F1
giảm 0,0315 (`dl-cat-s2` 0,6025 → `dl-cat-s2-cw` 0,5710). Nó kéo mô hình về
phía các lớp nhỏ, đúng như thiết kế. Mặc định là tắt. Hai lần chạy này đo trên
`mps` ngày 15/09, nên chênh lệch 0,0315 đáng tin (lớn hơn nhiều biên nhiễu
0,003 ở §5.5) nhưng từng con số riêng lẻ thì không tái lập được.

### 5.2 Ước lượng lương

**Lược đồ chia tách v2 — tính điểm trên `dev`, 2.698 tin có công khai mức
lương.** Đây là các con số hiện tại.

| Run | Phương pháp | MAE (triệu) | RMSE (triệu) | R²(log) |
|---|---|---|---|---|
| *ngưỡng* | dự đoán trung vị, 13,0, cho tất cả | *5,70* | *10,52* | *−0,059* |
| *trần "biết ngành"* | trung vị theo ngành, dùng nhãn thật | *5,57* | *10,33* | *−0,022* |
| `probe-sal-0920` | Ridge trên vector PhoBERT | 4,42 | 8,36 | 0,466 |
| **`dl-sal-cpu-0920`** | Dense, SmoothL1Loss (Huber), lr 3e-4, đã chuẩn hóa | **4,13** | **8,13** | **0,515** |
| `dl-sal-rnn` | Bi-GRU‖Bi-LSTM→CNN (T8, GPU) | **3,92** | 8,14 | **0,562** |

RMSE lấy từ `rmse_trieu` trong `artifacts/dl-sal-cpu-0920/metrics.json`, từ `rmse`
trong `artifacts/eda/summary.json` cho hai mốc, và cho `probe-sal-0920` từ dòng
của chính lần chạy đó trong [04-results.md](04-results.md). RMSE gấp đôi MAE vì bị
lỗi lớn ở đuôi lương cao kéo lên: trên `predictions_dev.parquet` của `dl-sal-s2`,
2.571 tin dưới 30 triệu có RMSE 4,49, còn 127 tin từ 30 triệu trở lên có RMSE 32,43.

Head hồi quy **vượt ngưỡng 1,57 triệu (−27,5 %)**: R² trên thang log đi từ âm
lên **0,515**, nghĩa là mô hình đọc được tín hiệu lương từ văn bản mà riêng
nhãn ngành không cung cấp được ([05 §6](05-phan-tich-du-lieu.md)). Đây là biên
độ rõ ràng hơn so với kết quả lược đồ v1 bên dưới (−17,6 %) — tập v2 nhỏ hơn,
tách rời theo nhóm, vẫn cho cùng kiến trúc này tổng quát hóa tốt hơn ở đây.

**Kết quả probe tuyến tính đảo ngược phát hiện ở v1.** Ở v1, Ridge trên cùng
bộ vector (`probe-sal`) đạt điểm **tệ hơn cả dự đoán trung vị** (MAE 6,60) —
kết luận khi đó là tín hiệu lương tồn tại trong các vector nhưng chỉ ở dạng
phi tuyến. Ở v2, `probe-sal-0920` đạt R² **0,466**, đã đi được phần lớn quãng
đường tới 0,515 của head dense, và rõ ràng tốt hơn ngưỡng.

**Lược đồ chia tách v1 — tính điểm trên `val`, 5.095 tin. Dữ liệu lịch sử,
không so sánh được với bảng trên.**

| Run | Phương pháp | MAE (triệu) | R²(log) |
|---|---|---|---|
| *ngưỡng* | dự đoán trung vị, 13,0, cho tất cả | *5,86* | *−0,063* |
| *trần "biết ngành"* | trung vị theo ngành, dùng nhãn thật | *5,75* | *−0,032* |
| `probe-sal` | Ridge trên vector PhoBERT | 6,60 | −0,004 |
| `dl-sal-v2` | dense(256), 40 epoch | 4,83 | 0,381 |
| `dl-sal-v3-long` | cùng cấu hình, patience 15 | 4,88 | 0,357 |

Hai lượt chạy v1 cùng cấu hình cho ra 4,83 và 4,88: **biến thiên giữa các lượt
chạy vào khoảng 0,05 triệu**, nên đừng đọc một chênh lệch nhỏ hơn thế như một
cải thiện.

Đáng chú ý từ v1: Ridge trên cùng bộ vector cho ra **6,60** — *tệ hơn cả dự
đoán trung vị*. Cùng đặc trưng, cùng nhãn; khác biệt là khối dense chuẩn hóa
đầu vào và học một hàm phi tuyến. Ở v1 kết luận là tín hiệu nằm trong các vector
nhưng không ở dạng tuyến tính; ở v2 kết luận này đảo ngược (bảng trên).

**CafeBERT cho bài lương (T8.8, T8.11, 2026-09-28).** CafeBERT 512 token, họ `masked` (tin bị cắt: `dev` 5,7 %, `train` 4,5 %), head Dense cùng cấu hình `dl-sal-cpu-0920`, 5 seed (42–46); PhoBERT Dense cũng chạy đủ 5 seed (`dl-sal-cpu-s4x`). `dev`, 2.698 tin có công bố lương:

| Cấu hình | MAE (triệu) | RMSE | R²log | R²raw | ±20 % |
|---|---|---|---|---|---|
| PhoBERT 256, Dense | 4,143 ± 0,021 | 8,155 | 0,512 | 0,363 | 52,4 % |
| CafeBERT 512, Dense | 4,130 ± 0,022 | 8,237 | 0,513 | 0,350 | 52,0 % |
| CafeBERT 512, + lớp 512 | 4,117 ± 0,048 | 8,203 | 0,519 | 0,355 | 51,8 % |

Ghép theo seed, ΔMAE: CafeBERT − PhoBERT −0,013 (tốt hơn 3/5 seed); + lớp 512 − PhoBERT −0,026 (2/5); + lớp 512 − CafeBERT −0,014 (3/5). Mọi khác biệt nằm trong dải seed (~0,05 triệu) — **không phân biệt được**. Ridge probe trên vector CafeBERT: MAE 4,36 (PhoBERT 4,42). Vì T8.8 không thắng, head rnn trên CafeBERT (T8.9) không chạy.

**Hàm mất mát bất đối xứng (T2.1, 2026-10-17).** Cùng Dense CafeBERT 512, chỉ đổi Huber sang quantile (τ = 0,5 / 0,7 / 0,9) hoặc Huber bất đối xứng (τ = 0,7 / 0,9), 3 seed mỗi cấu hình. Không cấu hình nào vừa giảm MAE ≥ 30 tr vừa giữ MAE toàn bộ trong 0,05 tr: τ = 0,5 cho 4,082 nhưng đuôi không giảm; τ > 0,5 kéo đuôi xuống tới 16,38 nhưng MAE toàn bộ lên 4,35–8,53. Huber được giữ. Bảng tách ngưỡng: [07 — Đuôi phải](07-bai-toan-luong.md#đuôi-phải-thử-hàm-mất-mát-bất-đối-xứng-t21-2026-10-17).

> **Nguồn số liệu:** `artifacts/dl-sal-cafe-dense-512*/metrics.json`, `artifacts/dl-sal-cpu-{0920,s43..s46}/metrics.json`, `artifacts/embeddings/cafebert-*-masked-len512.json`.

### 5.3 Nó sai ở đâu

Phân lớp (`dl-cat-v2`, đọc từ `predictions_dev.parquet`):

| Lớp | F1 | n |
|---|---|---|
| `nhóm_nghề_khác` | **0,000** | 48 |
| `kỹ_thuật_điện_điện_tử_viễn_thông` | 0,411 | 207 |
| `thiết_kế_nghệ_thuật_giải_trí…` | 0,441 | 470 |
| `tài_chính_kế_toán_ngân_hàng_bảo_hiểm` | **0,851** | 713 |

Lớp gộp chung (catch-all) `nhóm_nghề_khác` bị bỏ rơi hoàn toàn — đúng như
[05 §2](05-phan-tich-du-lieu.md) đã dự đoán: 48 mẫu, nội dung lẫn lộn. Ba cặp
bị nhầm lẫn nhiều nhất đều là **ranh giới nhãn thật sự mờ nhòe**, không phải
lỗi mô hình:

| Nhầm lẫn | Số tin |
|---|---|
| `kinh_doanh…` → `du_lịch_nhà_hàng…` | 202 |
| `du_lịch_nhà_hàng…` → `kinh_doanh…` | 180 |
| `thiết_kế_nghệ_thuật…` → `xây_dựng_kiến_trúc…` | 133 |

Hồi quy (`dl-sal-v2`): MAE **3,70 triệu** trên các tin ≤ 30 triệu (4.833 tin)
nhưng **25,58 triệu** trên các tin > 30 triệu (262 tin). Mô hình dự đoán tối
đa **80,7** trong khi dữ liệu có một tin ở mức 275 triệu — nó **không dám đi
vào đuôi phải**, một hệ quả trực tiếp của việc huấn luyện trên `log1p` với hàm
mất mát huber. Ngành khó nhất là `nhóm_nghề_khác` (MAE 11,03), dễ nhất là
`nông_nghiệp_năng_lượng_môi_trường` (2,67).

### 5.4 Thất bại đầu tiên, giữ lại làm bằng chứng

Hai lượt chạy đầu tiên (`dl-cat-h256`, `dl-cat-h256-cw`) cho ra macro-F1
**0,042** — thấp hơn cả việc thay vector PhoBERT bằng số ngẫu nhiên.
`history.jsonl` cho biết lý do chỉ trong bốn dòng:

```
epoch 1  loss 2.63    val_macro_f1 0.028
epoch 2  loss 2.57    val_macro_f1 0.033
epoch 3  loss 2.65    val_macro_f1 0.042
epoch 4  loss 321.6   val_macro_f1 0.011   ← blew up
epoch 5  loss 1941.8  val_macro_f1 0.019
```

Vòng lặp huấn luyện phân kỳ tại epoch 4. Hai nguyên nhân, cả hai đều đo được:

1. **Các vector PhoBERT có tính dị hướng (anisotropic).** Cosin giữa hai tin
   tuyển dụng bất kỳ có trung vị **0,896** (p05 0,838 · p95 0,943) — mọi tin
   đều nằm trong một hình nón hẹp. `LayerNorm` chuẩn hóa *theo từng mẫu*, nên
   nó không thể loại bỏ hướng chung đó.
2. **lr 1e-3 quá lớn** cho loại đầu vào này, khi không có clip gradient.

Cách sửa: chuẩn hóa theo từng chiều bằng thống kê của `train` (lưu thành
`scaler.npz` cùng với lượt chạy, vì đường suy luận phải dùng chính xác các con
số đó), clip chuẩn gradient (gradient norm) ở 1,0, hạ lr xuống 3e-4. Kết quả:
**0,042 → 0,5987**.

Bài học đáng giá hơn cả con số: `probe-cat` (LogReg trên cùng bộ vector,
macro-F1 **0,5867**) chính là thứ phân biệt "đặc trưng kém" với "head mô hình
bị hỏng". Một mô hình tuyến tính có nghiệm lồi và không có tốc độ học nào để
sai — nếu nó đạt 0,59, vấn đề chắc chắn không nằm ở đặc trưng. Chạy lại bằng
`python scripts/probe_embeddings.py --task category`.

> **Về cột thời gian trong [04-results.md](04-results.md):** các lượt chạy
> này chồng lấn nhau trên cùng một máy 6 lõi, nên số giây **không so sánh
> được giữa các dòng**. Một epoch trên các vector đã cache tốn khoảng 10–15
> giây trên máy rảnh.


---

[← Phân tích dữ liệu](05-phan-tich-du-lieu.md) · [Lộ trình →](09-lo-trinh.md)

### 5.5 Tái lập: vì sao mọi lần chạy đều đặt trên `cpu`

Ngày 2026-09-20, khi chạy lại mô hình nền để đo bằng bộ chỉ số mới,
`dl-cat-s2` (chạy 15/09, macro-F1 0,6025) **không tái lập được**: cùng seed,
cùng dữ liệu, cùng mã nguồn, kết quả ra 0,6013.

Truy nguyên bằng cách dựng một git worktree tại đúng commit `12a847c1` của lần
chạy cũ và chạy **mã nguồn nguyên bản** ngày hôm đó: cũng ra 0,6013. Vậy không
phải do thay đổi mã. Loại trừ tiếp: cache vector (không đổi từ 13/09), split và
`manifest.json` (không đổi từ 10/09), kiến trúc, seed, `torch` 2.2.2, cùng chuỗi
`platform`.

Nguyên nhân là **thiết bị**. Trên `mps`, tám lần chạy cùng một cấu hình cho:

| Thiết bị | macro-F1 qua các lần chạy | Thời gian |
|---|---|---|
| `mps` | 0,6012 · 0,6013 · 0,6013 · 0,6013 · 0,6025 · 0,6041 · 0,6041 · 0,6041 | 13–15 s |
| `cpu` | 0,6030 · 0,6030 · 0,6030 (giống từng chữ số) | 12–16 s |

Biên dao động của `mps` là **0,003 macro-F1** — lớn hơn nhiều khác biệt mà một
thí nghiệm nhỏ muốn đo. `cpu` cho đúng một số mỗi lần và **không chậm hơn**:
head dense chỉ 768→256→128→16, quá nhỏ để GPU có lợi ích. Từ đó `train_dl.py`
mặc định `--device cpu` (AGENTS.md Rule 13 điều 5).

Ba hệ quả được ghi lại ở đây vì chúng ràng buộc cách đọc mọi bảng phía trên:

1. Các con số `*-cpu-0920` tái lập được; các con số `-s2` (đo trên `mps`) thì
   không, và được giữ lại như dữ liệu lịch sử.
2. Trên các lần chạy `mps` cũ, **mọi chênh lệch dưới 0,003 macro-F1 là nhiễu**.
   Hai kết luận vẫn đứng vững vì vượt xa biên đó: `--class-weight` (−0,0315) và
   focal loss (−0,0058).
3. `env.json` từ nay ghi thêm `numpy`, `pandas`, `scikit_learn` — ba thư viện
   mà việc không ghi lại đã khiến lần truy nguyên này mất nhiều bước hơn cần
   thiết.

Lần chạy lương không bị ảnh hưởng theo cách này: `dl-sal-s2` tái lập trên `mps`
tới từng chữ số cuối (MAE 4,14868613775178). Nhưng chuyển sang `cpu` vẫn đổi kết
quả (4,13, hội tụ ở epoch 19 thay vì 26) — hai thiết bị là hai đường số học khác
nhau, nên bảng §5.2 dùng lần chạy `cpu` cho nhất quán.

### 5.6 T8 — head đọc token thay vì trung bình gộp

Hai lượt chạy trên đọc **vector đã gộp trung bình**: PhoBERT xuất `[256, 768]`
mỗi tin, cache nén còn `[768]` bằng trung bình có mặt nạ trước khi tới Dense —
xem [02 §4](02-vietnamese-nlp.md#4-luồng-phobert-thực-sự-chạy-những-bước-nào).
T8 hỏi: phép trung bình đó có vứt mất thông tin đáng giữ không? `BiGruLstmCnn`
đọc thẳng `[256, 768]` (SpatialDropout → Bi-GRU ‖ Bi-LSTM → Conv1d → avg/max
pool có mặt nạ → dense), giữ thứ tự và phủ định mà trung bình xoá mất.

Chạy trên GPU Colab T4 (`--device cuda`, không tái lập được từng chữ số như
`cpu` — xem cảnh báo cuối mục), cấu hình theo Tran–Vo–Luu 2022 (arXiv:2112.11052):
`--hidden 100 --conv-channels 50`, 1,30 M tham số so với 0,2 M của Dense.

**Phân lớp — so cặp trên cùng 3.812 dòng `dev`, 1.000 mẫu bootstrap**
(`evaluate.bootstrap_indices` + `paired_delta`):

| So sánh | Δ macro-F1 | KTC 95% | P(RNN thắng) | Kết luận |
|---|---|---|---|---|
| `dl-cat-rnn-ce` so `dl-cat-ce-cpu-0920` | +0,0017 | [−0,017, +0,019] | 0,595 | **không phân biệt được với nhiễu** |
| `dl-cat-rnn-focal` so `dl-cat-focal-cpu-0920` | +0,0064 | [−0,009, +0,023] | 0,766 | không phân biệt được |
| CE: cùng theo Δ accuracy | +0,0159 | [+0,004, +0,028] | **0,994** | thật, nhưng đến từ acc chứ không macro-F1 |

macro-F1 gần như đứng yên (0,6030 → 0,6046) trong khi accuracy nhích thật
(0,6501 → 0,6655, P=0,994): RNN đúng thêm ở các lớp lớn — 58,4 % số dòng cả
hai mô hình cùng đúng, 8,1 % chỉ RNN đúng, 6,6 % chỉ Dense đúng — mà không đều
trên 16 lớp. So từng ngành (`dl-cat-rnn-ce` với `dl-cat-ce-cpu-0920`): RNN hơn
ở **8/16** ngành (lớn nhất +0,056 ở `kinh_doanh…`, n=786) và thua ở 8/16 (nặng
nhất −0,095 ở `nông_nghiệp_năng_lượng_môi_trường`, n=37 — mẫu quá nhỏ để tin).
Đúng chỗ probe tuyến tính từng chỉ ra: phần lớn tín hiệu đã nằm sẵn trong 768
chiều gộp; head đọc token mua thêm rất ít trên bài phân lớp.

**Lương — cùng cách bootstrap trên 2.698 dòng có nhãn:**

| So sánh | Δ MAE (triệu) | KTC 95% | P(RNN tốt hơn) | Kết luận |
|---|---|---|---|---|
| `dl-sal-rnn` so `dl-sal-cpu-0920` | −0,216 (RNN nhỏ hơn) | [+0,097, +0,343]* | **1,000** | **thật, −5,1 %** |
| Cùng cặp, RMSE | −0,004 | [−0,38, +0,34] | 0,498 | không phân biệt được |

*KTC ghi theo chiều `Dense − RNN`, dương nghĩa là RNN tốt hơn. MAE giảm thật
(3,92 so với 4,13 triệu) nhưng RMSE gần như không đổi (8,14 so với 8,13) — tách
theo mức lương thật trên `predictions_dev.parquet` cho thấy vì sao: RNN cải
thiện ở phần dưới 30 triệu (MAE 3,09 so với 3,23, n=2.571) nhưng cải thiện chỉ
1,8 triệu ở phần đuôi ≥ 30 triệu (MAE 20,63 so với 22,45, RMSE gần như bằng
nhau: 31,29 so với 31,46, n=127) — head đọc token không sửa được vấn đề đuôi
phải đã nêu ở §5.3, chỉ khá hơn một chút ở phần thân phân phối.

**Ablation nhánh (T8.5):** `dl-cat-rnn-ce` (cả hai nhánh) macro-F1 0,6046 —
mốc so sánh cho hai lần chạy `--branches gru` và `--branches lstm`.
⛔ **Chưa có số liệu** cho hai lần chạy đó; xem `TASKS.md` T8.5.

> **Tái lập, khác với §5.5:** các lần chạy T8 dùng `--device cuda` trên Colab
> vì head RNN quá chậm để chạy `cpu` cho vừa một phiên (đo ở máy chính: 23
> phút/epoch trên `cpu`, 8,5 phút trên `mps`, so với ~4,4 phút/epoch đo được
> trên T4). Nghĩa là **từng chữ số của các con số T8 không tái lập được**, cùng
> lý do `mps` không tái lập được ở §5.5 — chỉ khác biệt lớn hơn biên nhiễu mới
> đáng tin. `dl-cat-rnn-ce` có hai lần chạy: lần đầu bị trần 35 phút cắt ở
> macro-F1 0,6026 (`stopped_by: time`, giữ lại làm dữ liệu), lần sau đủ giờ hội
> tụ tự nhiên ở 0,6046 (`stopped_by: patience`) — con số trong bảng trên là lần
> sau.


### 5.7 T4.1 — đa nhiệm, trunk dense (2026-10-02)

**Mô hình.** `src/vietjobs/dl/train_mtl.py`, lớp `MultiTaskHead` trong `heads.py`. Vector CafeBERT 512 token đã gộp, họ `masked` (trunk của cả hai bài chỉ đọc bản đã che). Trunk chung: LayerNorm → Linear 1024→256 → GELU → Dropout 0,3. Hai đầu riêng, mỗi đầu 256→128→out (16 lớp / 1 giá trị `log1p` lương). Loss:

`loss = CE(cat) + α · SmoothL1(sal)`, phần lương chia cho số tin có lương trong batch — 28,5 % tin không có lương chỉ góp vào loss phân lớp.

Mỗi bài giữ best epoch riêng (cat theo macro-F1, sal theo MAE, `best.pt` / `best_sal.pt`), dừng sớm khi cả hai cùng không cải thiện 8 epoch. AdamW lr 3e-4, batch 256, `cpu`. `dev`: 3.812 tin (cat), 2.698 tin có lương (sal).

**Quét α, seed 42.** Ở α = 1, loss lương chỉ bằng 0,06 lần loss phân lớp (epoch 9, `history.jsonl`) — trunk gần như chỉ học cho bài phân lớp.

| Run | α | macro-F1 | MAE (triệu) | α·loss_sal / loss_cat (epoch 9) |
|---|---|---|---|---|
| `dl-mtl-cafe512-a1-s42` | 1 | 0,6065 | 4,22 | 0,06 |
| `dl-mtl-cafe512-a5-s42` | 5 | 0,6175 | 4,16 | 0,25 |
| `dl-mtl-cafe512-a10-s42` | 10 | 0,6020 | 4,15 | 0,47 |
| `dl-mtl-cafe512-a20-s42` | 20 | 0,5954 | 4,13 | 0,89 |

Luật chọn, đặt trước khi đọc bảng: MAE thấp nhất trong các α có macro-F1 không kém α = 1 quá 0,003 → **α = 5**. Run α = 5 đạt best ở đúng trần 40 epoch, nên chạy lại với `--epochs 80` trên 3 seed.

**Ba seed (42–44), `--epochs 80`, so với Dense đơn nhiệm CafeBERT 512 cùng seed** (`dl-cat-cafe-dense-512*`, `dl-sal-cafe-dense-512*`):

| Cấu hình | macro-F1 | MAE (triệu) | Δ macro-F1 ghép seed | Δ MAE ghép seed |
|---|---|---|---|---|
| MTL α = 1 | 0,6056 ± 0,0067 | 4,199 ± 0,023 | −0,0004 (thắng 1/3) | +0,081 (tốt hơn 0/3) |
| MTL α = 5 | 0,6103 ± 0,0085 | 4,146 ± 0,027 | +0,0043 (thắng 2/3) | +0,028 (tốt hơn 1/3) |
| Đơn nhiệm Dense | 0,6060 | 4,118 | — | — |

Δ là MTL trừ đơn nhiệm; Δ MAE dương nghĩa là MTL kém hơn. Với α = 5, phân lớp nhích lên nhưng nằm trong dải seed (độ lệch chuẩn 0,0085). Bài lương vẫn kém đơn nhiệm. Trunk dense chung **chưa thắng** đơn nhiệm ở bài nào một cách phân biệt được với nhiễu. α = 5 được giữ cho trunk RNN (đợt vast.ai thứ 3, `scripts/vast_run_cafe_mtl.sh`).

> ⛔ **Chưa có số liệu** cái giá của việc che trên đầu phân lớp (T4.1).

> **Nguồn số liệu:** `artifacts/dl-mtl-cafe512-a{1,5,10,20}-s42/`, `artifacts/dl-mtl-cafe512-a{1,5}-e80-s{42,43,44}/` (`metrics.json`, `history.jsonl`), các dòng tương ứng trong [04-results.md](04-results.md).

### 5.8 T12.1 — nối vector PhoBERT và CafeBERT, head dense (2026-10-15)

Hai encoder đông lạnh, không nhúng lại: PhoBERT 256 token (768 chiều) ‖ CafeBERT 512 token (1024 chiều) → head dense 1792 → 256 → 128 → 16 (phân lớp) hoặc 1 (lương). Cấu hình giữ nguyên `dl-cat-ce-cpu-0920` và `dl-sal-cpu-0920`: CE, không cân lớp, `--device cpu`, seed 42–46, chọn trên `dev`. Lệnh: `train_dl.py --task {category,salary} --max-len 256 --concat-encoder cafebert --concat-max-len 512 --seed S`. Bài lương dùng họ `masked` cho cả hai cache (Quy tắc 3).

| Bài toán | Nối PhoBERT ‖ CafeBERT | PhoBERT Dense | CafeBERT Dense |
|---|---|---|---|
| `category`, macro-F1 | **0,6107** ± 0,0064 | 0,6032 ± 0,0029 | 0,6037 ± 0,0037 |
| `salary`, MAE (triệu) | **4,0652** ± 0,0258 | 4,1430 ± 0,0211 | 4,1302 ± 0,0224 |

Δ ghép theo seed (nối − tham chiếu), KTC 95 % bootstrap trên 5 seed, B = 2.000:

| Bài toán | Tham chiếu | Δ | KTC 95 % | seed cải thiện |
|---|---|---|---|---|
| `category` | PhoBERT Dense | +0,0075 | [+0,0008; +0,0142] | 4/5 |
| `category` | CafeBERT Dense | +0,0071 | [+0,0003; +0,0123] | 4/5 |
| `salary` | PhoBERT Dense | −0,0778 | [−0,1008; −0,0526] | 5/5 |
| `salary` | CafeBERT Dense | −0,0650 | [−0,0884; −0,0464] | 5/5 |

Đọc kết quả: nối hai encoder cải thiện nhẹ phân lớp (+0,007 macro-F1, so với biên nhiễu 0,003 đo ở §5.5) và cải thiện rõ hơn bài lương (MAE thấp hơn khoảng 0,07 triệu, cả 5 seed đều tốt hơn). Các KTC chỉ dùng 5 seed nên rất thô; KTC của phân lớp sát 0. Chưa đo nhiễu cho từng tham chiếu theo dữ liệu, chưa có số trên `test`.

Lớp tệ nhất ở seed 42 là `nhóm_nghề_khác` (F1 0,2069, 25 mẫu `dev`): hàng nhầm lẫn của lớp này (16 ô, mỗi ô là số mẫu đúng lớp này bị đoán thành lớp đó) nằm ở `artifacts/dl-cat-concat-cpu-s42/confusion_worst_row.csv`. Hàng đó rải trên nhiều lớp, ô lớn nhất là `sản_xuất_lao_động_phổ_thông_cơ_khí` (8 trên 25).

> **Nguồn số liệu:** `artifacts/dl-{cat,sal}-concat-cpu-s{42..46}/metrics.json`; tham chiếu `artifacts/dl-cat-ce-cpu-{0920,s43..s46}`, `dl-cat-cafe-dense-512{,-s43..s46}`, `dl-sal-cpu-{0920,s43..s46}`, `dl-sal-cafe-dense-512{,-s43..s46}`; bảng và KTC từ `scripts/t121_concat_stats.py` → `artifacts/t121/summary.json`; các dòng trong [04-results.md](04-results.md).

### 5.9 T17 — đa nhiệm với hàm mất mát gộp từ hai bài đơn nhiệm, trunk dense (2026-10-21)

**Hàm mất mát.** `loss = CE(cat) + α · SmoothL1(sal)`, α = 5, trong đó mỗi vế đúng bằng hàm của bài đơn nhiệm tương ứng: phân lớp dùng trọng số lớp *effective number* (β = 0,999) và label smoothing 0,05; lương dùng SmoothL1 β = 0,1 với trọng số mẫu theo mật độ hiệu dụng. Đầu vào là vector gộp 4 tầng cuối (`last4`). `train_mtl.py` nhận các cờ `--cw-mode effective --cw-beta 0.999 --label-smoothing 0.05` (mặc định giữ công thức cũ, nên các run trước đó tái tạo được). Seed 42, `patience` 15, `cuda`. Run mới mang đuôi `-v2`; run cũ không bị đụng.

**Điều kiện chấm.** Mỗi run được huấn luyện và chấm trên **cùng một máy** (3090, Vast.ai). Trước khi chấm `test`, `scripts/check_mtl_dev.py` chấm lại `dev` bằng đúng đường chấm và so với `metrics.json`; cả 5 run MTL Dense khớp tuyệt đối. `test` và `ext37k-sal` được chấm bằng `eval_dense_all.py` (ngoại lệ 2026-10-15 của Rule 5: số `test` là test-informed). Phân lớp trên `ext37k` dùng nhãn `strict` (2.812 tin), lương dùng 6.111 tin.

| Encoder | Dev F1 cũ | **Dev F1 `-v2`** | Dev MAE (triệu) cũ → `-v2` | Test F1 | Test MAE (triệu) | Ext37K F1 | Ext37K MAE (triệu) |
|---|---|---|---|---|---|---|---|
| PhoBERT | 0,5809 | **0,6068** | 4,261 → 4,221 | 0,6061 | 4,373 | 0,5210 | 5,079 |
| CafeBERT | 0,5854 | **0,6190** | 4,128 → 4,122 | 0,6153 | 4,354 | 0,5330 | 5,278 |
| ViSoBERT | 0,5487 | **0,5888** | 4,629 → 4,564 | 0,5931 | 4,724 | 0,4592 | 7,794 |
| XLM-R | 0,5784 | **0,6014** | 4,330 → 4,216 | 0,6011 | 4,392 | 0,5056 | 5,366 |
| BamiBERT | 0,5720 | **0,6086** | 4,268 → 4,265 | 0,6094 | 4,472 | 0,5209 | 6,168 |

Đọc kết quả: trên `dev`, macro-F1 của cả năm encoder tăng khi đổi sang hàm mất mát mới (từ +0,023 ở XLM-R đến +0,040 ở ViSoBERT), còn MAE lương gần như không đổi. Mỗi encoder chỉ có một seed, nên chưa tách được hiệu ứng khỏi nhiễu giữa các seed. ViSoBERT yếu rõ ở `ext37k` (MAE 7,794 triệu, Spearman 0,243), kém hẳn bốn encoder còn lại.

Bài lương đơn nhiệm, trunk dense, `last4 + cw + β = 0,1`, 5 seed (42–46), cùng điều kiện chấm:

| Encoder | Dev MAE (triệu) | Test MAE (triệu) | Test R² log | Ext37K MAE (triệu) | Ext37K Spearman |
|---|---|---|---|---|---|
| PhoBERT | 4,208 ± 0,061 | 4,415 ± 0,054 | 0,508 ± 0,011 | 5,068 ± 0,056 | 0,647 ± 0,034 |
| CafeBERT | 4,146 ± 0,038 | 4,375 ± 0,024 | 0,520 ± 0,009 | 5,348 ± 0,163 | 0,582 ± 0,066 |
| ViSoBERT | 4,584 ± 0,027 | 4,706 ± 0,020 | 0,427 ± 0,004 | 5,859 ± 0,379 | 0,454 ± 0,080 |
| XLM-R | 4,301 ± 0,024 | 4,478 ± 0,058 | 0,485 ± 0,013 | 6,467 ± 0,283 | 0,415 ± 0,040 |
| BamiBERT | 4,321 ± 0,039 | 4,481 ± 0,034 | 0,484 ± 0,011 | 5,527 ± 0,143 | 0,564 ± 0,039 |

Độ lệch chuẩn là độ lệch chuẩn mẫu (n − 1) trên 5 seed.

**Trunk RNN, hàm mất mát cũ (CE trọng số nghịch đảo tần suất, không label smoothing, lớp cuối, không `last4`).** Hai run đã huấn luyện và chấm cùng máy; PhoBERT chỉ có `test` từ lần chấm trước đó, chưa có `ext37k`.

| Encoder | Dev F1 | Dev MAE (triệu) | Test F1 | Test Acc | Ext37K F1 | Ext37K MAE (triệu) |
|---|---|---|---|---|---|---|
| PhoBERT (256) | 0,6107 | 3,666 | 0,5992 | 0,6316 | ⛔ | ⛔ |
| CafeBERT (512) | 0,6030 | 3,766 | 0,6037 | 0,6404 | 0,5569 | 4,547 |
| ViSoBERT (512) | 0,5990 | 3,903 | 0,5952 | 0,6305 | 0,5536 | 5,217 |

**Trunk RNN, hàm mất mát gộp mới (`-v2`).** `dl-mtl-caf-rnn-b01-cw-s42-v2`: `--head rnn --last4`, loss như trên, `patience` 12, `cuda`, 1× RTX 4090 (Vast.ai), huấn luyện và chấm trên cùng máy; dừng sớm ở epoch 42 (epoch tốt nhất ngành 21, lương 30); cổng `check_mtl_dev.py` khớp (F1 0,6322 · MAE 3,700 triệu).

| Mô hình | Dev F1 | Dev MAE (triệu) | Test F1 | Test Acc | Ext37K F1 | Ext37K MAE (triệu) |
|---|---|---|---|---|---|---|
| CafeBERT (512), loss cũ | 0,6030 | 3,766 | 0,6037 | 0,6404 | 0,5569 | 4,547 |
| CafeBERT (512), loss gộp mới `-v2` | 0,6322 | 3,700 | 0,6278 | 0,6682 | 0,6090 | 5,215 |
| PhoBERT (256), loss cũ | 0,6107 | 3,666 | 0,5992 | 0,6316 | ⛔ | ⛔ |
| PhoBERT (256), loss gộp mới `-v2` | 0,6261 | 3,653 | 0,6242 | 0,6659 | 0,5997 | 4,846 |
| XLM-R (512), loss gộp mới `-v2` | 0,6285 | 3,794 | ⛔ | ⛔ | ⛔ | ⛔ |
| ViSoBERT (512), loss gộp mới `-v2` | 0,6135 | 3,845 | ⛔ | ⛔ | ⛔ | ⛔ |
| BamiBERT (1024), loss gộp mới `-v2` | 0,6267 | 3,660 | 0,6344 | 0,6701 | 0,6107 | 5,018 |

Với cùng encoder và cùng trunk RNN, đổi sang hàm mất mát gộp mới tăng macro-F1 `dev` từ 0,6030 lên 0,6322, `test` từ 0,6037 lên 0,6278 và `ext37k` từ 0,5569 lên 0,6090; MAE lương `dev` giảm từ 3,766 xuống 3,700 triệu. Với PhoBERT (256 token, huấn luyện và chấm trên 1× RTX 3090 Ti, dừng sớm ở epoch 58; epoch tốt nhất ngành 21, lương 46): macro-F1 `dev` tăng từ 0,6107 lên 0,6261 và `test` từ 0,5992 lên 0,6242, MAE lương `dev` 3,666 → 3,653 triệu, nhưng RMSE `dev` tăng từ 7,215 lên 7,469 triệu và R² log giảm từ 0,6384 xuống 0,6123. Phần `ext37k` của PhoBERT loss cũ chưa có số liệu. Một seed nên chưa tách được hiệu ứng khỏi nhiễu giữa seed.

Ba run còn lại cùng cấu hình `-v2` (một seed, `cuda`). XLM-R chạy lại có `--resume`, dừng sớm ở epoch 60 (epoch tốt nhất ngành 21, lương 48). ViSoBERT dừng sớm ở epoch 58 (ngành 31, lương 46). BamiBERT do tác giả dừng sau epoch 62 (ngành 21, lương 62); bước ghi kết quả bị lỗi, nên `metrics.json` được dựng lại từ `history.jsonl` và chỉ có macro-F1, MAE, R² log. Trên `dev`, CafeBERT có macro-F1 cao nhất trong 5 encoder, còn MAE thấp nhất thuộc về PhoBERT (3,653) và BamiBERT (3,660); CafeBERT đứng thứ ba (3,700).

> ⛔ **CHƯA CÓ SỐ LIỆU** (T17): `test` và `ext37k` của XLM-R và ViSoBERT `-v2`.

**Một lần chấm bị loại.** Lần chấm đầu của `eval_mtl_all.py` và `eval_dense_all.py` trên một máy khác máy huấn luyện cho `test` cao hơn `dev` ở mọi mô hình Dense (khoảng 0,03–0,09 macro-F1), tức vector lúc chấm không trùng vector lúc huấn luyện; các số đó bị loại, không dùng ở bất cứ bảng nào. Cách khắc phục là huấn luyện lại và chấm trên cùng một máy, kèm cổng `check_mtl_dev.py` như trên.

> **Nguồn số liệu:** `artifacts/dl-mtl-{pho,caf,vis,xlm,bam}-dense-last4-cw-s42{,-v2}/{metrics.json,metrics_test.json,external_37k/metrics.json}`; `artifacts/dl-sal-{pho,cafe,visobert,xlmr,bamibert}-dense-last4-b01-cw-s{42..46}-v2/` (cùng ba file); `artifacts/dl-mtl-{pho,caf,vis}-rnn-b01-cw-s42/`, `artifacts/dl-mtl-{caf,pho,xlm,vis,bam}-rnn-b01-cw-s42-v2/` (`metrics.json`, `metrics_test.json`, `external_37k/metrics.json`); các dòng `*-v2` trong [04-results.md](04-results.md); `logs/vast-dot20/` (log huấn luyện và chấm).

### 5.10 T23 — sáu cấu trúc trên lược đồ chia v3 `splits-sal17-11c` (2026-11-25, RNN 2026-11-28)

**Dữ liệu khác hẳn các mục trên.** Lược đồ v3 (AGENTS.md Rule 5 mục 7) chỉ giữ tin có công bố lương, loại xung đột nhãn trên 17 cột trước khi chia, rồi chia 8:2 → 9:1 với seed 20260826: train 21.801 / dev 2.422 / test 6.056. Văn bản là 3 cột `*_masked` gốc, với 8 trường thêm nối vào `requirements_masked`. Cả hai bài đọc họ `masked` (`category` qua `--family masked`). Không so được số ở mục này với bất kỳ mục nào ở trên, vì `dev` và `test` đều khác.

**Cấu hình chung cho cả 6 cấu trúc.** `last4`, lr 3e-4, weight decay 0,01, dropout 0,3, tối đa 80 epoch, `patience` 12, Dense hidden 256. Phân lớp: CE + trọng số lớp *effective number* β 0,999 + label smoothing 0,05. Lương: SmoothL1 β 0,1 + `--class-weight`. Đa nhiệm: α = 5. Dense chạy 5 seed (42–46) trên `cpu`, trên máy desktop Windows (Python 3.12, torch 2.11.0+cu128, numpy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1). Mọi run đều dừng sớm theo `patience`.

**Độ dài tối đa và phần bị cắt** (train, đo bằng đúng tokenizer của `encode.py`):

| Encoder | max_len | Tin bị cắt | Token bị mất | Token/tin trung vị |
|---|---|---|---|---|
| PhoBERT | 256 | 67,4 % | 21,4 % | 292 |
| CafeBERT | 512 | 18,7 % | 5,2 % | 392 |
| XLM-R | 512 | 18,7 % | 5,2 % | 392 |
| ViSoBERT | 512 | 17,3 % | 5,0 % | 380 |
| BamiBERT | 1024 | 0,24 % | 0,10 % | 372 |

**Kết quả trên `dev` (2.422 tin), trung bình ± độ lệch chuẩn mẫu trên 5 seed:**

| Encoder | Dense ngành F1-macro | Dense lương MAE (triệu) | Dense lương R² log | MTL Dense F1-macro | MTL Dense MAE (triệu) | MTL Dense R² log |
|---|---|---|---|---|---|---|
| PhoBERT | 0,6182 ± 0,0067 | 4,146 ± 0,031 | 0,549 ± 0,006 | 0,6116 ± 0,0021 | 4,115 ± 0,032 | 0,560 ± 0,008 |
| CafeBERT | **0,6231 ± 0,0047** | **4,122 ± 0,014** | **0,555 ± 0,009** | **0,6248 ± 0,0033** | **4,092 ± 0,017** | **0,568 ± 0,008** |
| XLM-R | 0,6159 ± 0,0038 | 4,138 ± 0,028 | 0,547 ± 0,003 | 0,6092 ± 0,0070 | 4,158 ± 0,009 | 0,548 ± 0,006 |
| ViSoBERT | 0,5795 ± 0,0064 | 4,529 ± 0,035 | 0,458 ± 0,011 | 0,5818 ± 0,0054 | 4,531 ± 0,055 | 0,458 ± 0,004 |
| BamiBERT | 0,6149 ± 0,0033 | 4,159 ± 0,034 | 0,550 ± 0,011 | 0,6066 ± 0,0069 | 4,171 ± 0,022 | 0,547 ± 0,006 |

**Đọc kết quả.** CafeBERT đứng đầu cả ba cấu trúc Dense. Khoảng cách giữa CafeBERT, PhoBERT, XLM-R và BamiBERT nhỏ, cùng cỡ độ lệch chuẩn giữa seed. ViSoBERT kém rõ ở cả hai bài: thấp hơn khoảng 0,04 F1-macro và cao hơn khoảng 0,4 triệu MAE. Lần này ViSoBERT không sụp đổ. Đa nhiệm cho MAE thấp hơn Dense lương đơn nhiệm ở PhoBERT và CafeBERT, nhưng chênh lệch chỉ khoảng 1–2 lần độ lệch chuẩn. Với PhoBERT, 8 trường thêm phần lớn rơi vào đoạn bị cắt, nên PhoBERT gần như không đọc được thông tin mới mà T23 thêm vào.

**Cắt bỏ hay cắt đoạn (T23.5c).** Ở bảng trên, phần đuôi của tin dài hơn `max_len` bị bỏ. Lần chạy đối chứng dùng `encode.py --chunked`: tin dài được chia thành các đoạn liền nhau dài `max_len` (kể cả token đặc biệt), mỗi đoạn qua encoder riêng, rồi vector tin là trung bình mọi token của mọi đoạn. Tin vừa một đoạn cho đúng vector cũ: trên PhoBERT, 799 tin `dev` và 7.118 tin train ngắn trùng tuyệt đối (sai khác lớn nhất 0). Mọi thứ khác giữ nguyên, cùng 5 seed. Δ là trung bình hiệu số cùng seed (cắt đoạn − cắt bỏ) ± độ lệch chuẩn của hiệu số; ngoặc là số seed tốt hơn trên 5.

| Encoder | Dense ngành F1-macro | Δ | Dense lương MAE (triệu) | Δ | MTL F1-macro | Δ | MTL MAE (triệu) | Δ |
|---|---|---|---|---|---|---|---|---|
| PhoBERT | 0,6203 ± 0,0044 | +0,0021 ± 0,0069 (4) | **4,087 ± 0,032** | **−0,059 ± 0,033 (5)** | 0,6161 ± 0,0061 | +0,0045 ± 0,0045 (3) | **4,053 ± 0,029** | **−0,062 ± 0,025 (5)** |
| CafeBERT | **0,6296 ± 0,0023** | **+0,0064 ± 0,0029 (5)** | 4,103 ± 0,033 | −0,018 ± 0,024 (4) | **0,6258 ± 0,0032** | +0,0010 ± 0,0052 (2) | 4,063 ± 0,015 | −0,029 ± 0,017 (5) |
| XLM-R | 0,6171 ± 0,0038 | +0,0012 ± 0,0042 (3) | 4,137 ± 0,035 | −0,001 ± 0,033 (3) | 0,6138 ± 0,0052 | +0,0045 ± 0,0062 (4) | 4,139 ± 0,018 | −0,020 ± 0,013 (5) |
| ViSoBERT | 0,5807 ± 0,0033 | +0,0012 ± 0,0047 (2) | 4,528 ± 0,024 | −0,001 ± 0,031 (1) | 0,5765 ± 0,0068 | −0,0053 ± 0,0043 (0) | 4,509 ± 0,047 | −0,022 ± 0,029 (3) |
| BamiBERT | 0,6144 ± 0,0033 | −0,0006 ± 0,0003 (0) | 4,159 ± 0,035 | −0,000 ± 0,005 (2) | 0,6063 ± 0,0062 | −0,0004 ± 0,0024 (4) | 4,173 ± 0,023 | +0,002 ± 0,003 (1) |

**Đọc kết quả.** Encoder càng bị cắt nhiều thì càng được lợi. PhoBERT, mất 21,4 % token khi cắt bỏ, được lợi rõ nhất ở bài lương: MAE giảm khoảng 0,06 triệu và R² log tăng khoảng 0,02 ở cả 5 seed, cả Dense lẫn MTL. Ở bài ngành, PhoBERT chỉ tăng +0,002, nằm trong nhiễu. CafeBERT (mất 5,2 % token) tăng F1-macro Dense +0,0064 ở cả 5 seed, khoảng 2 lần độ lệch chuẩn của hiệu số, và giảm MAE MTL ở cả 5 seed. XLM-R chỉ đổi rõ ở MTL lương. ViSoBERT không đổi rõ. BamiBERT gần như không đổi, đúng với việc chỉ 0,24 % số tin của nó dài hơn 1024 token. Sau khi cắt đoạn, CafeBERT dẫn đầu bài ngành (0,6296) và PhoBERT dẫn đầu bài lương (MAE 4,087 Dense, 4,053 MTL), nhưng khoảng cách lương giữa PhoBERT và CafeBERT (0,016 Dense, 0,010 MTL) nhỏ hơn độ lệch chuẩn giữa seed.

**Phần RNN (T23.7–T23.10, cắt đoạn).** Đầu RNN BiGRU-LSTM-CNN (`--hidden 100 --conv-channels 50`) đọc vector từng token `last4` thay cho vector gộp. Mọi đoạn của một tin được nối thành một dãy, không có trần độ dài. Cache lưu token thật, không đệm, và batch được đệm theo tin dài nhất trong batch. Cấu hình còn lại giống phần Dense; seed 42, `cuda`. PhoBERT, CafeBERT, XLM-R và ViSoBERT chạy trên desktop (RTX 5060 8 GB, torch 2.11.0+cu128); BamiBERT chạy trên vast đợt 29 (RTX 5060 Ti 16 GB, torch 2.14.1+cu132). Mức lệch giữa hai máy chưa đo. Kết quả trên `dev` (2.422 tin), một seed; ngoặc là epoch tốt nhất / số epoch đã chạy:

| Encoder | RNN ngành F1-macro | RNN lương MAE (triệu) | RMSE (triệu) | R² log | MTL RNN F1-macro | MTL MAE | MTL R² log |
|---|---|---|---|---|---|---|---|
| PhoBERT | 0,6330 (15/27) | **3,540** (75/80) | 7,519 | 0,652 | **0,6399** | 3,72 | 0,618 |
| CafeBERT | **0,6406** (19/31) | 3,610 (32/44) | **7,177** | 0,650 | 0,6320 | **3,51** | **0,658** |
| XLM-R | 0,6290 (19/31) | 3,556 (75/80) | 7,339 | **0,655** | 0,6284 | 3,68 | 0,631 |
| ViSoBERT | 0,6210 (16/28) | 3,715 (79/80) | 7,499 | 0,621 | 0,6167 | 3,74 | 0,605 |
| BamiBERT | 0,6402 (24/36) | 3,553 (51/63) | 7,242 | 0,653 | 0,6298 | 3,70 | 0,629 |

**Đọc kết quả.** RNN hơn Dense cắt đoạn ở mọi ô, ở cả 5 encoder. Bài lương tăng nhiều nhất: MAE giảm 0,49–0,81 triệu và R² log tăng khoảng 0,08–0,17 so với trung bình 5 seed Dense. Bài ngành tăng ít hơn: +0,013 (PhoBERT), +0,011 (CafeBERT), +0,012 (XLM-R), +0,040 (ViSoBERT), +0,026 (BamiBERT). CafeBERT và BamiBERT dẫn bài ngành (0,6406 và 0,6402); ViSoBERT thấp nhất ở cả ba cấu trúc. Đa nhiệm chỉ hơn đơn nhiệm ở hai ô: ngành với PhoBERT (+0,007) và lương với CafeBERT (MAE −0,10 triệu, MAE thấp nhất của mục này). Ba run lương PhoBERT, XLM-R, ViSoBERT có epoch tốt nhất 75–79 trên trần 80. Lần chạy RNN lương CafeBERT đầu tiên dừng ở epoch 53 khi desktop khởi động lại (tốt nhất epoch 52, MAE 3,568), không để lại `best.pt`; bảng ghi lần chạy lại từ đầu. Các run MTL không ghi `env.json`.

**Chấm `test` và ext37k (T28, Đợt 30, 2026-12-02).** Mô hình chốt `dl-mtl-cafebert-rnn-sal17chunk-s42` được chọn trên `dev` trước khi mở `test`. Mỗi run chấm `test` đúng một lần từ `best.pt` đã lưu, không huấn luyện lại; số dưới đây là test-informed và không dùng để chọn lại mô hình. Trước khi chấm, cả 165 run qua cổng: nhúng lại `dev` trên máy chấm (RTX 5080) và so với `metrics.json`; mọi run lệch dưới 1e-3. Ext37k: 6.114 tin sau khử trùng; ngành chấm strict trên 2.814 tin đơn nhãn qua bảng ánh xạ 60 → 16 chưa duyệt; lương là nhãn bạc trích bằng regex (precision 97,0 %, [10-danh-gia-ngoai.md](10-danh-gia-ngoai.md) §3.4). "(chốt)" chỉ áp dụng cho cột MTL RNN.

**Dense cắt đoạn (cấu hình chính), trung bình ± sd trên 5 seed — `test` (6.056 tin) và ext37k:**

| Encoder | Ngành F1 test | Ngành F1 ext37k | Lương MAE test | Lương MAE ext37k | MTL F1 test | MTL MAE test | MTL F1 ext37k | MTL MAE ext37k |
|---|---|---|---|---|---|---|---|---|
| PhoBERT | 0,6073 ± 0,0021 | 0,5408 ± 0,0147 | 4,402 ± 0,032 | 6,429 ± 0,426 | 0,6061 ± 0,0049 | 4,354 ± 0,049 | 0,5442 ± 0,0123 | 6,422 ± 0,281 |
| CafeBERT | 0,6192 ± 0,0034 | 0,5418 ± 0,0370 | 4,345 ± 0,058 | 6,113 ± 0,362 | 0,6176 ± 0,0049 | 4,301 ± 0,024 | 0,5457 ± 0,0280 | 5,800 ± 0,450 |
| XLM-R | 0,6008 ± 0,0029 | 0,5300 ± 0,0182 | 4,487 ± 0,034 | 5,544 ± 0,252 | 0,5974 ± 0,0036 | 4,457 ± 0,021 | 0,5146 ± 0,0194 | 5,527 ± 0,139 |
| ViSoBERT | 0,5787 ± 0,0033 | 0,5123 ± 0,0072 | 4,748 ± 0,023 | 6,056 ± 0,353 | 0,5690 ± 0,0064 | 4,714 ± 0,056 | 0,5143 ± 0,0160 | 6,185 ± 0,277 |
| BamiBERT | 0,6037 ± 0,0030 | 0,5559 ± 0,0119 | 4,461 ± 0,033 | 6,169 ± 0,139 | 0,5999 ± 0,0044 | 4,475 ± 0,036 | 0,5477 ± 0,0132 | 6,082 ± 0,307 |

**RNN cắt đoạn, seed 42 — `test` và ext37k:**

| Encoder | RNN ngành F1 test | ext37k | RNN lương MAE test | ext37k | MTL RNN F1 test | MAE test | F1 ext37k | MAE ext37k | ρ ext37k |
|---|---|---|---|---|---|---|---|---|---|
| PhoBERT | 0,6277 | 0,6544 | 3,832 | 5,552 | 0,6254 | 3,969 | 0,6134 | 5,941 | 0,608 |
| **CafeBERT** (chốt) | 0,6314 | 0,6296 | 3,961 | 6,599 | 0,6174 | 3,932 | 0,6206 | 7,310 | 0,638 |
| XLM-R | 0,6211 | 0,6223 | 3,909 | 6,013 | 0,6216 | 4,034 | 0,6279 | 5,350 | 0,630 |
| ViSoBERT | 0,6156 | 0,6236 | 4,021 | 6,905 | 0,5929 | 4,176 | 0,6102 | 5,512 | 0,526 |
| BamiBERT | 0,6195 | 0,6294 | 3,871 | 5,851 | 0,6215 | 4,029 | 0,6242 | 5,150 | 0,664 |

**Đọc kết quả.** Trên `test`, thứ tự giữa các cấu trúc giữ như trên `dev`: RNN hơn Dense ở mọi encoder, rõ nhất ở bài lương (MAE 3,83–4,18 so với 4,30–4,75 triệu). Mô hình chốt có MAE `test` thấp nhất trong năm MTL RNN (3,932) nhưng macro-F1 `test` (0,6174) thấp hơn PhoBERT, XLM-R và BamiBERT. Trên ext37k, mô hình chốt có MAE kém nhất nhóm MTL RNN (7,310) dù Spearman ρ cao thứ hai (0,638): nó đoán lương thấp hơn thực tế một cách hệ thống — dự đoán/thật trung vị 0,63, lệch trung bình −6,57 triệu; trên `dev` tỉ lệ này là 0,946. Bù một hằng số trên thang log đưa MAE về 5,290. BamiBERT gần như không lệch (tỉ lệ 1,04, lệch +0,40 triệu).

> ⛔ **CHƯA CÓ SỐ LIỆU** (T23): mốc không mô hình trên `splits-sal17-11c`.

> **Nguồn số liệu:** `artifacts/dl-{cat,sal,mtl}-{phobert,cafebert,xlmr,visobert,bamibert}-dense-sal17{,chunk}-s{42..46}/metrics.json`, `metrics_test.json`, `external_37k/metrics.json` (cả RNN); `external_37k/predictions.parquet` của 4 MTL RNN (`scripts/t28_ext_bias.py`) và `env.json`; `artifacts/dl-{cat,sal,mtl}-{phobert,cafebert,xlmr,visobert,bamibert}-rnn-sal17chunk-s42/metrics.json`; các dòng `*-dense-sal17-*`, `*-dense-sal17chunk-*` và `*-rnn-sal17chunk-*` trong [04-results.md](04-results.md); run chết: `logs/desktop/dl-sal-cafebert-rnn-sal17chunk-s42-chet-0445.txt`; cổng vector trùng: `logs/t23-chunk-gate.txt` (đầu ra của `logs/chunk_gate.py`, desktop, 2026-11-25); phần bị cắt: `artifacts/embeddings/splits-sal17-11c/*-train-masked-len*-last4.json` (`truncated_frac`) và `logs/t23-truncation.txt` (đầu ra của `logs/measure_trunc.py`, train và dev, máy desktop, 2026-11-25).

### 5.11 T34 — dò tuyến tính trên vector của mô hình chốt (v3, 2026-12-04)

Phạm vi: học trên `train` v3 (21.801 tin), chấm trên `dev` v3 (2.422 tin). Vector là cache
CafeBERT 512, 4 lớp cuối, cắt đoạn, họ `masked`. Mô hình chốt cũng đọc đúng cache này.
LogReg (C=1,0) và Ridge (alpha=1,0) chạy trên `cpu`. LogReg dừng ở `max_iter=1000` khi chưa
hội tụ hẳn, sklearn có cảnh báo.

| Run | Mô hình | F1-macro | Acc | MAE (triệu) | R² log |
|---|---|---|---|---|---|
| `probe-cafebert-cat-sal17chunk` | LogReg trên vector | 0,5943 | 0,6606 | — | — |
| `probe-cafebert-sal-sal17chunk` | Ridge trên vector | — | — | 4,20 | 0,536 |
| `dl-mtl-cafebert-rnn-sal17chunk-h256-s42` | mô hình chốt | 0,6425 | 0,6775 | 3,480 | 0,667 |

Thân RNN đa nhiệm hơn probe **0,0482** macro-F1 và giảm MAE **0,72 triệu** trên cùng vector.

> **Nguồn số liệu:** dòng `probe-cafebert-cat-sal17chunk`, `probe-cafebert-sal-sal17chunk`
> trong [04-results.md](04-results.md); `artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/metrics.json`.
