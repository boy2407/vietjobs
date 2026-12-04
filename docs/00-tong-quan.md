# VietJobs — khung sườn dự án

Bản đồ tổng thể: từ file CSV thô đến hệ thống dự đoán. Mọi con số trong tài
liệu này đều được đo trực tiếp, không phải ước lượng.

> Mermaid hiển thị trực tiếp trong VS Code (Ctrl+Shift+V) và trên GitHub.
> Không cần cài đặt gì thêm.

> **Tài liệu sống.** Kho tài liệu này phải được cập nhật ngay sau mỗi thay đổi
> thực sự — một thí nghiệm mới, một module mới, một hạng mục công việc hoàn
> thành. Các quy tắc nằm trong [../AGENTS.md](../AGENTS.md).

> **Thay đổi hướng đi, 2026-09-08.** Mô hình chính của luận văn này là một
> **mạng sâu trên biểu diễn PhoBERT**, hiện giải hai tác vụ bằng hai mạng riêng
> biệt. Mốc để đối chiếu là hai lần chạy nền `dl-cat-s2` và `dl-sal-s2` cùng các
> sàn không dùng mô hình trong [04-results.md](04-results.md).

---

## Bắt đầu từ đâu

| Bạn là ai | Đọc theo thứ tự này |
|---|---|
| **Mới với ML/DL** | [nen-tang/](nen-tang/00-index.md) trước → rồi đến [01](01-data-audit.md) → [05](05-phan-tich-du-lieu.md) → [06](06-baseline-dl.md) |
| **Đã quen bài toán, muốn hiểu dự án** | [01](01-data-audit.md) → [05](05-phan-tich-du-lieu.md) → [06](06-baseline-dl.md) → [09](09-lo-trinh.md) |
| **Muốn thay đổi code** | [08](08-ma-nguon.md) → [03](03-protocol.md) → [09](09-lo-trinh.md) |
| **Muốn xem kết quả** | [04-results.md](04-results.md) → [06](06-baseline-dl.md) |
| **Muốn viết báo cáo luận văn** | [bao-cao/](bao-cao/00-index.md) — bảng điều khiển cho biết chương nào đã xong và chương nào đang chờ số liệu đo |

---

## 1. Khung sườn tổng thể

```mermaid
%%{init:{'theme':'base','themeVariables':{
  'primaryColor':'#EFF3F1','primaryTextColor':'#141F1D','primaryBorderColor':'#54625E',
  'lineColor':'#54625E','fontSize':'13px','fontFamily':'Be Vietnam Pro, Segoe UI, sans-serif',
  'clusterBkg':'#FFFFFF','clusterBorder':'#C3CFCB','edgeLabelBackground':'#FFFFFF',
  'secondaryColor':'#FFFFFF','tertiaryColor':'#FFFFFF','mainBkg':'#FFFFFF',
  'nodeTextColor':'#141F1D','titleColor':'#141F1D'}}}%%
flowchart LR
    classDef default fill:#FFFFFF,stroke:#54625E,stroke-width:1.5px,color:#141F1D
    RAW["<b>VietJobs.csv</b><br/>48,092 tin tuyển dụng<br/>18 cột"]
    CLEAN["<b>1 · Làm sạch</b><br/>dataset.py<br/>→ 47,707 dòng"]
    VI["<b>2 · Tiếng Việt</b><br/>vitext.py<br/>tách từ cho PhoBERT"]
    SPLIT["<b>3 · Chia tách</b><br/>theo nhóm · 8:2 rồi 9:1<br/>34,354/3,812/9,541"]
    EDA["<b>4 · Phân tích</b><br/>analyze_data.py · trên file thô<br/>độ lệch 25.5:1 · eta² 0.032"]
    ENC["<b>5 · Nhúng</b><br/>PhoBERT đóng băng<br/>768 chiều · đã cache"]
    A["<b>TASK 1</b><br/>Ngành nghề · 16 lớp<br/>dense → softmax<br/>─────────<br/>dev macro-F1 <b>0.6030</b><br/>sàn đa số 0.0214<br/><i>lược đồ v2 · cpu — T1.3</i>"]
    B["<b>TASK 2</b><br/>Ước lượng lương<br/>dense → huber<br/>─────────<br/>dev MAE <b>4.13M</b><br/>mốc 5.70M<br/><i>lược đồ v2 · cpu — T1.4</i>"]

    RAW --> CLEAN --> VI --> SPLIT --> EDA --> ENC
    ENC --> A
    ENC --> B

    classDef done fill:#E2F0EC,stroke:#0E6B5B,stroke-width:2px,color:#0E6B5B
    classDef ok fill:#FFFFFF,stroke:#0E6B5B,stroke-width:1.5px,color:#141F1D
    classDef data fill:#EFF3F1,stroke:#54625E,stroke-width:1.5px,color:#141F1D
    class RAW data
    class CLEAN,VI,SPLIT,ENC ok
    class EDA,A,B done
```

**Xanh lá = đã đo, có dòng kết quả.**

| Giai đoạn | Trạng thái | Bằng chứng | Chi tiết |
|---|---|---|---|
| Làm sạch | đã xong | `manifest.json` — 47.707 dòng, đã loại 385 bản trùng | [01](01-data-audit.md) |
| Xử lý tiếng Việt | đã xong | tách từ, 0 lỗi trên 48 nghìn tin tuyển dụng; PhoBERT **yêu cầu bắt buộc** văn bản đã tách từ | [02](02-vietnamese-nlp.md) |
| Chia tách | **làm lại 2026-09-09** | `train:test` = 8:2, sau đó `train:dev` = 9:1 → 34.354 / 3.812 / 9.541 · 0 nhóm bị rò rỉ, đủ 16 lớp trong cả ba tập | [01](01-data-audit.md#7-chia-tách-dữ-liệu--theo-nhóm-không-theo-dòng) |
| **Phân tích dữ liệu** | **đã xong, 2026-09-12 (T1.1)** | Phạm vi là **file gốc**, 47.707 dòng (Quy tắc 8). Cả 7 hình đã được tạo lại, bao gồm hình 07 (độ dài token) — độ lệch 25,5 : 1 · tỉ lệ công khai lương 71,5 % · eta² = 0,032 · `max_len=256` giữ lại 91,5 % số token. `summary.json` được tạo lại toàn bộ; các mốc sàn không mô hình đã đo lại trên các tập chia v2 | [05](05-phan-tich-du-lieu.md) |
| Vector nhúng PhoBERT | **đã xong, 2026-09-13 (T1.2)** | đã mã hóa lại trên lược đồ chia v2: `artifacts/embeddings/{train,dev}-{raw,masked}-len256.npy`, shape (34354, 768) / (3812, 768) | [06](06-baseline-dl.md) |
| **Baseline phân lớp (DL)** | **đã xong, đo lại trên `cpu` 2026-09-20 (T1.3, T2.4)** | `dl-cat-ce-cpu-0920` macroF1=0.6030 · F1=0.6413 · acc=0.6501; `dl-cat-focal-cpu-0920` (focal γ=2) macroF1=0.5972 — lược đồ chia v2, tập `dev` (3.812 dòng). **Kết quả chính (2026-09-27):** Dense `dl-cat-ce-cpu-0920` và RNN hai nhánh `dl-cat-rnn-ce`; các task xử lý nhãn (T2.2, T2.3, T2.5) đã bỏ.các task xử lý nhãn (T2.2, T2.3, T2.5) đã bỏ. T2.6–T2.8 (2026-10-17): nhãn mềm theo nhóm không cải thiện (`dl-cat-soft-cpu-s43..45` macroF1 0.5998 so với 0.6033 của `dl-cat-ce-cpu`, TB 3 seed). **T8.6 (2026-09-27):** CafeBERT đóng băng + Dense `dl-cat-cafe-dense` 0.6058 (256 token), `dl-cat-cafe-dense-512` 0.6077 — không phân biệt được với PhoBERT (bootstrap KTC chứa 0) | [06](06-baseline-dl.md#51-phân-lớp-nghề-nghiệp) |
| **Baseline ước lượng lương (DL)** | **đã xong, đo lại trên `cpu` 2026-09-20 (T1.4)** | `dl-sal-cpu-0920` MAE=4.13tr · RMSE=8.13tr · R2log=0.515 · ±20%=52.6% trên lược đồ chia v2, tập `dev` (2.698 dòng có công khai lương) | [06](06-baseline-dl.md#52-ước-lượng-lương) |
| **Nối hai encoder (T12.1)** | **đã chạy 10 lần trên `cpu` 2026-10-15, chờ merge** | phân loại macro-F1 **0,6107 ± 0,0064** (5 seed; PhoBERT Dense 0,6032, CafeBERT Dense 0,6037) · lương MAE **4,0652 ± 0,0258** tr (PhoBERT 4,1430, CafeBERT 4,1302) · [06 §5.8](06-baseline-dl.md) |
| **Đa nhiệm (T4.1)** | **đang làm — trunk dense xong 2026-10-02; T17 (loss gộp mới, `-v2`) xong 2026-10-21 cho 5 MTL Dense** | Trunk dense CafeBERT 512, họ `masked`, α = 5, 3 seed: macroF1=0.6103 ± 0.0085 · MAE=4.146 ± 0.027tr — chưa phân biệt được với Dense đơn nhiệm (0.6060 · 4.118tr). Trunk RNN: CafeBERT, ViSoBERT, PhoBERT đã chạy với loss cũ; loss gộp mới (T17) đã xong cho cả 5 encoder; macro-F1 `dev` cao nhất là CafeBERT (0,6322), MAE `dev` thấp nhất là PhoBERT (3,653 triệu); `test` và `ext37k` của XLM-R, ViSoBERT chưa chấm. T17, trunk dense, loss mới: macro-F1 `dev` tăng ở cả 5 encoder (+0,023 đến +0,040), một seed mỗi encoder | [06 §5.7](06-baseline-dl.md#57-t41--đa-nhiệm-trunk-dense-2026-10-02), [§5.9](06-baseline-dl.md#59-t17--đa-nhiệm-với-hàm-mất-mát-gộp-từ-hai-bài-đơn-nhiệm-trunk-dense-2026-10-21) |
| **T23 — lược đồ v3 `splits-sal17-11c`** | **đang làm — phần Dense xong 2026-11-25 (T23.2–T23.5, đối chứng cắt đoạn T23.5c); RNN 15/15 run (2026-11-28)** | 150 run Dense trên `cpu`, 5 seed, `dev` 2.422 tin. Cắt bỏ: CafeBERT dẫn đầu (ngành F1-macro 0,6231 ± 0,0047, lương MAE 4,122 ± 0,014 triệu). Cắt đoạn thay cắt bỏ: PhoBERT lương MAE 4,146 → 4,087 triệu (5/5 seed), CafeBERT ngành 0,6231 → 0,6296 (5/5 seed), BamiBERT không đổi. RNN cắt đoạn, 1 seed, hơn Dense ở cả 5 encoder: ngành CafeBERT 0,6406, BamiBERT 0,6402; lương MAE PhoBERT 3,540 triệu, BamiBERT 3,553 triệu; MTL RNN CafeBERT MAE 3,508 triệu (thấp nhất); ViSoBERT thấp nhất ở mọi cấu trúc. `test` và `ext37k` chưa chấm. Không so được với các dòng ở trên | [06 §5.10](06-baseline-dl.md#510-t23--sáu-cấu-trúc-trên-lược-đồ-chia-v3-splits-sal17-11c-2026-11-25-rnn-2026-11-28) |
| **T34 — mô hình chốt và mốc dò tuyến tính v3** | **đang làm — mô hình chốt và probe xong 2026-12-04** | Mô hình chốt `dl-mtl-cafebert-rnn-sal17chunk-h256-s42`, chọn trên `dev` v3 (F1-macro 0,6425, MAE 3,480 triệu; [ADR 0001](adr/0001-mo-hinh-chot.md)). Probe tuyến tính trên cùng vector: F1-macro 0,5943, MAE 4,20 triệu. Thân RNN hơn probe 0,0482 F1-macro và 0,72 triệu MAE | [06 §5.11](06-baseline-dl.md#511-t34--dò-tuyến-tính-trên-vector-của-mô-hình-chốt-v3-2026-12-04) |
| **Đánh giá chéo trên tập ngoài** | **đã chạy, 2026-09-17 (T7.3) — số tham khảo** | `dl-cat-s2` trên VietJobs-37K sau khử trùng (< 2 %) và ánh xạ 60 → 16: Gold-1000 strict macroF1=0.3977 [0.353, 0.443] · F1=0.5094 (n=529); test 37K strict macroF1=0.4525. Bảng ánh xạ còn `draft` | [10](10-danh-gia-ngoai.md) |

Việc còn lại: [09-lo-trinh.md](09-lo-trinh.md) và [../TASKS.md](../TASKS.md).

---

## 2. Mục lục — mỗi ghi chú trả lời một câu hỏi

| Ghi chú | Trả lời câu hỏi gì | Khi nào cần cập nhật |
|---|---|---|
| [01-data-audit.md](01-data-audit.md) | Dữ liệu thô bẩn ở đâu, được làm sạch thế nào, được chia tách ra sao | `clean()` thay đổi hoặc cách chia tách thay đổi |
| [02-vietnamese-nlp.md](02-vietnamese-nlp.md) | Xử lý tiếng Việt · chín bước · đường văn bản vào PhoBERT | Một bước tiền xử lý được thêm/bỏ · có dòng ablation mới |
| [03-protocol.md](03-protocol.md) | Luật chơi: seed, việc đụng vào test, ghi log, các chỉ số | Gần như không bao giờ — đây là hợp đồng |
| [04-results.md](04-results.md) | Mọi lượt chạy thí nghiệm (khởi động lại từ 2026-09-08) | **Mọi** lượt huấn luyện (tự động, chỉ thêm không sửa) |
| [05-phan-tich-du-lieu.md](05-phan-tich-du-lieu.md) | Độ lệch, phân phối, ranh giới · độ trải rộng lương theo ngành · mốc sàn không mô hình | Việc làm sạch thay đổi, hoặc có phép đo mới được thêm vào |
| [06-baseline-dl.md](06-baseline-dl.md) | Kiến trúc PhoBERT → dense · cả hai baseline · đường cong học | Một cấu hình DL tốt hơn hoàn tất |
| [07-bai-toan-luong.md](07-bai-toan-luong.md) | Tác vụ lương · cạm bẫy đã đo · thiên lệch chọn mẫu | Đầu ra lương hoàn tất một lượt chạy |
| [08-ma-nguon.md](08-ma-nguon.md) | Module nào làm việc gì, và chúng phụ thuộc lẫn nhau ra sao | Một module trong `src/` được thêm/sửa/xóa |
| [09-lo-trinh.md](09-lo-trinh.md) | Còn những việc gì phải làm, theo thứ tự nào | Một hạng mục công việc hoàn thành |
| [10-danh-gia-ngoai.md](10-danh-gia-ngoai.md) | Mô hình có tổng quát hóa sang tin tuyển dụng của người khác không · VietJobs-37K · khử trùng · ánh xạ 60 → 16 · hai quy ước chấm | Chạy lại `scripts/eval_external.py`, hoặc bảng ánh xạ được duyệt/sửa |
| [nen-tang/](nen-tang/00-index.md) | Khái niệm nền tảng cho người mới | Hiếm khi — các ghi chú nền tảng **không chứa số liệu kết quả** |
| [bao-cao/](bao-cao/00-index.md) | **Bản thảo luận văn** — sáu chương, viết bằng tiếng Việt, được ghép thành file Word cuối cùng | **Mọi** thay đổi thực sự — xem [../AGENTS.md](../AGENTS.md) Quy tắc 7 |

---

## 3. Đọc số liệu đúng chỗ nào

| Nguồn | Nội dung |
|---|---|
| [`data/processed/manifest.json`](../data/processed/manifest.json) | Số dòng, số nhóm, kích thước từng tập chia, seed, sha256 của file thô |
| [`artifacts/eda/summary.json`](../artifacts/eda/summary.json) | Mọi con số trong [05](05-phan-tich-du-lieu.md) — tạo lại bằng `python scripts/analyze_data.py` |
| [04-results.md](04-results.md) | Mỗi dòng ứng với một lượt huấn luyện — chỉ thêm không sửa |
| `artifacts/<run_id>/metrics.json` | Toàn bộ tập chỉ số của một lượt chạy |
| `artifacts/<run_id>/history.jsonl` | Mỗi dòng ứng với một epoch — đường cong học nằm ở đây |

---

**Những quy tắc không thay đổi:** test chỉ được đụng vào một lần, ở cuối cùng ·
[04-results.md](04-results.md) chỉ thêm không sửa · một bước tiền xử lý không
cải thiện được gì thì bị loại bỏ · **mọi thay đổi thực sự đều cập nhật lại kho
tài liệu này, và cả chương luận văn báo cáo nó**
([bao-cao/](bao-cao/00-index.md)). Chi tiết trong
[03-protocol.md](03-protocol.md) và [../AGENTS.md](../AGENTS.md).
