# Tóm tắt để thuyết trình — các khái niệm ML áp dụng vào VietJobs

> Tài liệu ôn tập, không phải một chương của khóa luận. Mỗi mục trả lời bốn câu:
> **nhớ một câu gì**, **VietJobs làm gì**, **con số nào chứng minh**, **viết ở đâu trong báo cáo**.
> Mọi số đo trên lược đồ chia v3 (`splits-sal17-11c`), chấm trên `dev`, trừ khi ghi khác.
> Trạng thái: ✅ đã viết trong báo cáo · 🟡 có nhưng chưa đủ · ⛔ chưa có số liệu.

---

## Phần A. Dữ liệu — "biết mình đang học từ cái gì"

### 1. Nguồn gốc, số mẫu, số nhãn ✅ (§3.1)
**Nhớ:** chưa biết dữ liệu từ đâu ra thì chưa được tin mô hình.
- Tin tuyển dụng tiếng Việt: 48.092 tin thô → 47.707 tin sau khi bỏ 385 tin trùng hoàn toàn.
- Bỏ 5.220 tin giống nhau ở 17 cột nhưng khác nhãn → giữ 30.279 tin có công bố lương.
- 16 nhóm ngành. Hai bài toán: phân loại ngành và ước lượng lương.

### 2. Phân phối lớp và mất cân bằng 🟡 (§3.5.1 — số cũ trên 47.707 dòng, chờ T27)
**Nhớ:** khi lớp lệch, độ chính xác (accuracy) nói dối; phải nhìn macro-F1.
- Lớp lớn nhất (kinh doanh – bán hàng) có 3.606 tin train; lớp nhỏ nhất (nông nghiệp – năng lượng) 118 tin → **lệch 30,6 lần**.
- Cách xử lý: trọng số lớp *effective number* (β 0,999) + label smoothing 0,05.

### 3. Thiếu, trùng, gán nhãn sai 🟡 (§3.2; phần nhãn sai đang ở Ch.4)
**Nhớ:** mô hình không thể giỏi hơn nhãn mà nó được học.
- Trùng: bỏ trùng hoàn toàn, rồi gom tin đăng lại thành nhóm (`group_id`).
- Nhãn mâu thuẫn: trong train còn 3.665 nhóm tin cùng tiêu đề–mô tả–yêu cầu nhưng mang nhiều nhãn (8.316 tin).
- Hệ quả: **trần nhiễu nhãn ≈ 0,81 macro-F1** — có mô hình hoàn hảo cũng không vượt được.

### 4. Chia Train/Dev/Test 🟡 (§3.4 — cần cập nhật v3)
**Nhớ:** train để học, dev để chọn, test để nói thật — và test chỉ được nhìn **một lần**.
- Chia hai tầng: train:test = 8:2, rồi train:dev = 9:1, seed 20260826.
- Kết quả: **21.801 / 2.422 / 6.056** tin. Chia theo nhóm: không nhóm tin nào nằm vắt qua hai tập.

### 5. Khác biệt phân phối giữa các tập 🟡 (mới đo, chưa viết vào báo cáo)
**Nhớ:** dev phải "giống" test; train lệch so với dev là chuyện cần giải thích.
- Dev và test gần như giống hệt nhau. **Train thì lệch**: kinh doanh 16,5 % (train) vs 19,4 % (dev); du lịch 7,6 % vs 12,4 %.
- Kiểm định χ² trên 3 tập: 414,4, p < 0,001. PSI train–dev 0,074, train–test 0,065 (dưới 0,1: lệch nhẹ).
- **Nguyên nhân:** train có 1,43 tin/nhóm, dev 1,00, test 1,02. Thuật toán chia đặt nhóm lớn trước, nên gần như mọi nhóm tin đăng lại rơi vào train.
- Lương thì không lệch: trung vị 13,5 triệu ở cả ba tập.

### 6. Nguy cơ rò rỉ dữ liệu (Data Leakage) ✅ (§3.3)
**Nhớ:** rò rỉ không báo lỗi — nó chỉ cho ra một điểm số đẹp giả.
- Bài lương chỉ đọc cột `*_masked` (con số lương trong văn bản bị che), một hàm duy nhất quyết định (`resolve_column`), có test canh.
- Chia theo nhóm để tin đăng lại không lọt từ train sang test.
- Kiểm tra lại v3: 0 tin còn con số đồng/USD trong đầu vào.

---

## Phần B. Đánh giá — "đo cái gì và so với ai"

### 7. Chỉ số đánh giá ✅ (Ch.4 nháp §3.8)
**Nhớ:** chọn một con số duy nhất để quyết định, các số khác để hiểu.
- Phân loại: **macro-F1** (mỗi lớp nặng như nhau, hợp với dữ liệu lệch), kèm F1 khi bỏ lớp "nhóm nghề khác".
- Lương: **MAE** (triệu đồng, dễ hiểu), RMSE, R² trên `log1p(lương)`.
- So hai mô hình: hiệu số phải vượt độ dao động giữa các seed.

### 8. Mô hình đối chứng (Baseline) ✅ (§3.6.6, §4.2) — ⛔ mốc trên v3 (T23)
**Nhớ:** không có mốc thì "0,63" không nói lên tốt hay dở.
- Hai tầng mốc: mốc không mô hình (đoán lớp đông nhất, đoán trung vị) và mô hình đơn giản trên cùng vectơ.
- Trên v3, Dense là mốc cho RNN: phân loại 0,6231 → 0,6406; lương R² log 0,555 → 0,653 (CafeBERT).

### 9. Hiệu năng con người (Human-level) ⛔ (chưa viết)
**Nhớ:** con người là ước lượng gần nhất của sai số tối thiểu (Bayes error).
- Chưa có người gán nhãn lại → không có số human-level.
- **Thay thế đo được:** trần nhiễu nhãn ≈ 0,81 đóng vai "mức tốt nhất có thể".

---

## Phần C. Chẩn đoán — "mô hình hỏng ở đâu"

### 10. Bias & Variance ❌ → mới đo, cần viết mục riêng ở Ch.4
**Nhớ:** khoảng cách tới trần = bias tránh được; khoảng cách train–dev = variance.
- **Bias tránh được (lớn):** mô hình tốt nhất 0,6406 vs trần 0,81 → hụt khoảng **0,17**. Đây là vấn đề chính → *thiếu khớp*.
- **Variance (nhỏ):** độ lệch chuẩn giữa 5 seed chỉ 0,002–0,006 macro-F1.
- **Dấu hiệu quá khớp nhẹ:** train loss vẫn giảm sau epoch tốt nhất, còn dev F1 tụt 0,01–0,015 (vd CafeBERT Dense 0,6231 → 0,6127). Dừng sớm (patience 12) giữ lại checkpoint tốt nhất.
- ⛔ Chưa ghi macro-F1 trên train từng epoch, nên chưa có con số train–dev trực tiếp.

### 11. Phân tích lỗi (Error Analysis) ✅ (§4.5)
**Nhớ:** đọc lỗi thật trước khi đổi mô hình.
- Cặp nhầm nhiều nhất: du lịch ↔ kinh doanh (74 + 36 lỗi), cũng là cặp có nhiều nhóm tin mâu thuẫn nhãn nhất (414).
- Lớp yếu nhất: "nhóm nghề khác" F1 0,24 (14 tin dev). Lớp mạnh nhất: tài chính 0,90–0,91.
- **Kết luận:** lỗi đi cùng nhiễu nhãn → sửa mô hình có giới hạn.

### 12. Nhãn sai (Incorrectly Labeled Data) 🟡 (rải ở Ch.1 §1.2, Ch.4)
**Nhớ:** chỉ sửa nhãn khi lỗi do nhãn chiếm phần lớn.
- 3.665 nhóm mâu thuẫn nhãn trong train; các cặp lớp mâu thuẫn trùng với các cặp mô hình nhầm.
- Quyết định của đề tài: **không sửa nhãn**, chỉ cải thiện bằng phương pháp và kiến trúc.

### 13. Khác biệt dữ liệu (Data Mismatch) 🟡 (§4.8 đánh giá ngoài; mục 5 ở trên)
**Nhớ:** train ≠ dev thì lỗi có thể do dữ liệu khác nhau, không phải do mô hình.
- Bên trong: train lệch dev (mục 5).
- Bên ngoài: chấm chéo trên bộ dữ liệu ngoài (ext37k), ánh xạ 60 → 16 ngành. ⛔ số v3 chờ T28.

---

## Phần D. Chiến lược — "cải thiện thế nào"

### 14. Transfer Learning 🟡 (Ch.2 §2.3; so sánh ở Ch.4)
**Nhớ:** mượn kiến thức của mô hình đã học trên kho văn bản lớn.
- 5 bộ mã hóa tiếng Việt / đa ngữ, **đóng băng**, chỉ học phần đầu mạng.
- Miền tiền huấn luyện quan trọng: ViSoBERT (học trên mạng xã hội) 0,5795, thấp hơn CafeBERT 0,6231 khoảng 0,04.

### 15. Orthogonalization ❌ (quy tắc có ở §3.8.3, chưa gọi tên)
**Nhớ:** mỗi núm chỉnh một việc; mỗi lần chỉ vặn một núm.
- Ví dụ: chỉ đổi "cắt bỏ" thành "cắt đoạn", giữ nguyên mọi thứ khác → CafeBERT Dense +0,0064, tăng ở cả 5/5 seed.
- Bias cao → đổi đầu mạng (Dense → RNN). Variance → dừng sớm, dropout. Nhãn nhiễu → hàm mất mát chống nhiễu.

### 16. End-to-End Learning ❌ (chưa viết; nên đặt ở Ch.5 §5.2)
**Nhớ:** end-to-end bỏ đặc trưng thủ công, nhưng cần nhiều dữ liệu.
- VietJobs chọn **nửa end-to-end**: văn bản → bộ mã hóa đóng băng → đầu mạng. Không tự thiết kế đặc trưng.
- Chưa tinh chỉnh toàn bộ bộ mã hóa (fine-tune) trên v3.

---

## Ba câu chốt khi thuyết trình
1. **Dữ liệu đặt trần:** nhiễu nhãn giới hạn phân loại ở ≈ 0,81 macro-F1.
2. **Vấn đề là bias, không phải variance:** hụt 0,17 so với trần, seed chỉ dao động 0,002–0,006.
3. **Mỗi cải tiến chỉ đổi một yếu tố**, và chỉ được tính khi vượt dao động giữa các seed.

> **Nguồn số liệu:** `data/processed/splits-sal17-11c/{train,dev,test}.csv` (số dòng, phân phối lớp,
> χ², PSI, tin/nhóm, trung vị lương; đo 2026-12-02); `artifacts/dl-*-sal17*-s{42..46}/history.jsonl`
> và `metrics.json` (epoch tốt nhất, dev F1 cuối, độ lệch seed); `tasks/T23-split-sal17.md`
> (5.220, 30.279); `tasks/T24-tran-nhan-11c.md` (trần 0,81, nhóm mâu thuẫn, cặp lỗi);
> Ch.4 Bảng 4.22–4.25.
