# T29 — nháp mục 4.8.3 Độ lệch và phương sai (bản 5, quanh bộ hình `bv-11…bv-16`)

Nháp cho Chương 4 của Doc báo cáo. Tác giả duyệt xong mới ghi vào Doc. Phân tích đầy đủ từng hình:
`tasks/T29-bieu-do-4.8.3.md`. Bản 4 ở commit `7803a5d`, bản 3 ở `0d982b3`.

| Hình trong Doc | Tệp |
|---|---|
| Hình 4.3 | `docs/figures/bv/bv-12a-macro-f1-train-dev-test.png` |
| Hình 4.4 | `docs/figures/bv/bv-12b-mae-train-dev-test.png` |
| Hình 4.5 | `docs/figures/bv/bv-11b-macro-f1-theo-epoch.png` |
| Hình 4.6 | `docs/figures/bv/bv-11c-mae-theo-epoch.png` |
| Hình 4.7 | `docs/figures/bv/bv-15-giam-sau-epoch-tot-nhat.png` |
| Hình 4.8 | `docs/figures/bv/bv-13a-on-dinh-macro-f1.png` |
| Hình 4.9 | `docs/figures/bv/bv-16b-ty-le-loi-xung-dot.png` |
| Hình 4.10 | `docs/figures/bv/bv-16a-top10-cap-nganh-loi.png` |

---

#### 4.8.3. Độ lệch và phương sai

Để tách độ lệch và phương sai (mục 2.4.2), đề tài chấm lại mô hình chốt trên 21.801 tin train, tại đúng hai checkpoint đã chọn theo dev. Độ lệch được đo bằng khoảng từ mốc tham chiếu tới điểm train. Phương sai được đo bằng khoảng từ điểm train tới điểm dev.

[Hình 4.3]
Hình 4.3: Macro-F1 của mô hình chốt trên train, dev, test so với mốc tham chiếu (train) và hai mốc cơ sở (dev)

[Hình 4.4]
Hình 4.4: MAE của mô hình chốt trên train, dev, test so với hai mốc cơ sở (dev)

Mô hình học được quy luật có ích. Trên dev, nó hơn dò tuyến tính trên cùng vectơ CafeBERT 0,0482 macro-F1 và 0,72 triệu MAE (Hình 4.3, 4.4).

Bài toán ngành bị giới hạn chủ yếu bởi độ lệch. Mốc tham chiếu 0,8133 là macro-F1 khi luôn đoán nhãn đa số của mỗi nội dung ba cột chính trên train (mục 4.6). Ngay trên train, mô hình còn thiếu 0,1157 so với mốc, gấp đôi khoảng train–dev 0,0550 (Hình 4.3). Mốc này chỉ gần đúng, vì mô hình đọc 11 cột chứ không phải ba.

Bài toán lương bị giới hạn chủ yếu bởi phương sai. MAE trên dev gấp 3,3 lần trên train: 3,480 so với 1,051 triệu (Hình 4.4). Bài toán lương không có mốc tham chiếu, nên độ lệch của lương không tính được.

[Hình 4.5]
Hình 4.5: Macro-F1 trên dev của mô hình chốt theo epoch; điểm train chấm tại checkpoint chọn

[Hình 4.6]
Hình 4.6: MAE trên dev của mô hình chốt theo epoch; điểm train chấm tại checkpoint chọn

Quá khớp theo epoch chỉ thấy ở đầu ngành. Macro-F1 dev đạt đỉnh 0,6425 ở epoch 19 rồi giảm còn 0,6161 ở epoch 80, trong khi mất mát phân loại trên train vẫn giảm từ 1,277 xuống 0,891 (Hình 4.5). Checkpoint chọn theo dev giữ lại điểm đỉnh. Đầu lương vẫn cải thiện tới epoch 78 (Hình 4.6), nên khoảng train–dev của lương không do học quá lâu.

[Hình 4.7]
Hình 4.7: Mức giảm macro-F1 dev từ epoch tốt nhất tới epoch cuối, 65 lần chạy thân Dense và 15 lần chạy thân RNN

Thân RNN quá khớp theo epoch rõ hơn thân Dense: trung vị mức giảm 0,0157 so với 0,0093 (Hình 4.7). Hai nhóm khác nhau cả về cấu hình lẫn số lần chạy, nên hình này không chứng minh số tham số là nguyên nhân.

[Hình 4.8]
Hình 4.8: Macro-F1 trên dev của 13 cấu hình thân Dense, mỗi cấu hình 5 lần chạy; vạch đứng là trung bình, thanh ngang là ± độ lệch chuẩn

Kết quả lặp lại được khi chạy lại. Độ lệch chuẩn macro-F1 của 13 cấu hình từ 0,0023 đến 0,0068, đều dưới ngưỡng hòa 0,008 (Hình 4.8). Đây là độ ổn định trên cùng tập train, không phải phương sai khi đổi tập train; mô hình chốt chỉ chạy một lần.

Từ dev sang test, macro-F1 giảm 0,016 và MAE tăng 0,37 triệu (Hình 4.3, 4.4). Mô hình giữ được kết quả trên dữ liệu chưa dùng để chọn mô hình. Khoảng nhỏ này không cho biết phương sai thấp: khoảng train–dev của lương vẫn lớn.

[Hình 4.9]
Hình 4.9: Số lỗi phân loại trên dev thuộc và không thuộc các cặp ngành có tin xung đột nhãn trong train

[Hình 4.10]
Hình 4.10: Mười cặp ngành có nhiều tin dev bị đoán sai nhất (cộng hai chiều)

Phần lớn lỗi phân loại nằm ở chỗ nhãn không nhất quán. 733 trên 781 lỗi (93,9 %) thuộc các cặp ngành mà train có tin cùng nội dung mang hai nhãn (Hình 4.9). Cả mười cặp nhiều lỗi nhất đều là cặp như vậy; riêng du lịch và kinh doanh chiếm 105 lỗi (Hình 4.10). Đây là liên hệ, chưa phải nhân quả, vì 62 trên 120 cặp ngành có xung đột.

Tóm lại, bài toán ngành bị giới hạn chủ yếu bởi độ lệch, và lỗi tập trung ở ranh giới có nhãn không nhất quán. Bài toán lương bị giới hạn chủ yếu bởi phương sai. Các hướng cải thiện nêu ở mục 5.3.

---

> **Nguồn số liệu:** train và dev: `artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/metrics_train.json`
> (`scripts/score_train_mtl.py`, Đợt 33, 2026-12-11); test: `metrics_test.json` cùng thư mục; mốc 0,8133:
> `artifacts/eda/t24-ceiling.json`; mốc cơ sở: `artifacts/eda/floors-sal17-11c.json` và dòng `probe-cafebert-*-sal17chunk`
> trong `docs/04-results.md`; đường học: `history.jsonl` của mô hình chốt; mức giảm và độ lệch chuẩn:
> `artifacts/eda/variance-v3.json`; lỗi và cặp xung đột: `artifacts/eda/loi-xung-dot-dev.json`. Mọi hình:
> `scripts/t29_figs_483.py`.
