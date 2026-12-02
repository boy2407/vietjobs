# T29 — draft text for Ch.4 §4.1 "Độ đo đánh giá"

Moved out of Ch.2 on 2026-12-02 (author chose to keep metrics in 4.1, as in the approved outline).
Renumber the equations to (4.x) when pasting into the Doc.

Độ đo đánh giá

Mỗi bài toán cần một độ đo chính duy nhất để quyết định mô hình nào tốt hơn; các độ đo khác chỉ để hiểu thêm. Với phân loại, đề tài dùng F1 trung bình macro (macro-F1). Với mỗi lớp c, độ chính xác Pc là tỉ lệ đoán đúng trong các mẫu được đoán là c, độ phủ Rc là tỉ lệ mẫu thuộc c được đoán đúng, và F1c = 2·Pc·Rc / (Pc + Rc). Macro-F1 là trung bình cộng F1c trên K lớp:

macro-F1 = (1/K) · Σc F1c        (2.1)

Macro-F1 coi mọi lớp nặng như nhau. Khi dữ liệu lệch lớp, độ chính xác tổng (accuracy) bị các lớp lớn chi phối: một mô hình luôn đoán lớp đông nhất vẫn có accuracy khá, nhưng macro-F1 rất thấp. Đề tài báo cáo thêm macro-F1 khi bỏ lớp “nhóm nghề khác”, vì lớp này không mô tả một ngành cụ thể và có rất ít mẫu (mục 3.5.1).

Với ước lượng lương, gọi yi là lương thật, ŷi là lương dự đoán (triệu đồng/tháng), n là số tin, và z = log(1 + y):

MAE = (1/n) · Σi |yi − ŷi|        (2.2)

RMSE = √[ (1/n) · Σi (yi − ŷi)² ]        (2.3)

R² = 1 − Σi (zi − ẑi)² / Σi (zi − z̄)²        (2.4)

MAE là độ đo chính vì đọc được trực tiếp bằng tiền: trung bình mỗi tin sai bao nhiêu triệu. RMSE phạt nặng các sai số lớn, nên cho biết mô hình có sai mạnh ở các tin lương cao hay không. R² tính trên thang log, cùng thang mà mô hình được huấn luyện, cho biết mô hình giải thích được bao nhiêu phần biến thiên của lương so với việc luôn đoán giá trị trung bình.

Khi so hai mô hình, chênh lệch chỉ được coi là có thật nếu lớn hơn độ dao động giữa các lần chạy với hạt giống ngẫu nhiên khác nhau. Vì vậy mỗi cấu hình được chạy với nhiều hạt giống và báo cáo trung bình kèm độ lệch chuẩn.

