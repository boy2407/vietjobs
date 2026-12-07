# MultiTaskRnn trên CafeBERT — sơ đồ kiến trúc

![](architecture.svg)

Run: `dl-mtl-cafebert-rnn-sal17chunk-s42` (split v3, `chunked`, cuda). Kích thước đọc từ
`artifacts/dl-mtl-cafebert-rnn-sal17chunk-s42/config.json`.

| Lớp | Cấu hình | Shape ra (một tin) |
|---|---|---|
| Input | CafeBERT đóng băng, trung bình 4 lớp cuối, `max_len 512` | 512 × 1024 |
| SpatialDropout | `Dropout2d` p = 0.2, tắt cả kênh trên mọi token | 512 × 1024 |
| Bi-GRU ‖ Bi-LSTM | 2 nhánh song song, mỗi nhánh 1 tầng, `hidden 100`, `pack_padded_sequence` | 2 × (512 × 200) |
| Conv1d | mỗi nhánh: k = 3, padding 1, 50 kênh, GELU | 2 × (50 × 512) |
| Pool | avg có mặt nạ ‖ max (pad = −inf), ghép 2 nhánh → **thân chung** | 200 |
| Đầu `cat` | LayerNorm → Linear 200→100 → GELU → Dropout 0.3 → Linear 100→16 | 16 logit |
| Đầu `sal` | LayerNorm → Linear 200→100 → GELU → Dropout 0.3 → Linear 100→1 | 1 (`log1p` lương, đã chuẩn hoá) |

Số tham số: chưa đo (không chạy `sum(p.numel())`).

Source: `src/vietjobs/dl/heads.py:119-213` (`BiGruLstmCnn`, `MultiTaskRnn`);
loss/optimizer `src/vietjobs/dl/train_mtl.py:203-214, 290`.

Cách đọc:
- Hình vẽ một chuỗi; thực tế GRU và LSTM chạy **song song** ("2×" trong shape), và hộp
  "FC×2" là **hai đầu riêng** (cat 16, sal 1) cùng đọc vector 200 chiều. Renderer chưa vẽ
  được nhánh, nên phần này nói bằng chữ.
- Ô "LN / FC" tồn tại ở **mỗi** đầu, không dùng chung.
- Loss = CE(cat) + 5 · SmoothL1(sal), lương chỉ tính trên tin có công bố lương.

Variance: `history.jsonl` chỉ có train **loss** và dev metric, không có train F1/MAE, nên
không lập được gap train–dev. Dev ở best epoch 66: macro-F1 0.6320, MAE 3.508 triệu
(`metrics.json`).
