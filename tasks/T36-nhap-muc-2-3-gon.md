# T36 — Nháp mục 2.3 (bản gọn, theo vấn đề)

Bản nháp chờ tác giả duyệt, chưa ghi lên Google Doc. Đánh số theo Doc: mục 2.3, tiểu mục
2.3.1–2.3.3, công thức (2.2)–(2.7) nối tiếp (2.1) ở mục 2.2.3, Bảng 2.1 (Chương 2 trên Doc
chưa có bảng nào khác). Hình nằm trong `docs/bao-cao/cong-thuc-2-3-gon/`.

---

## 2.3. Hàm mất mát và cách làm mượt dữ liệu trước khi học

Hàm mất mát là con số đo mô hình đoán sai nhiều hay ít. Mô hình học bằng cách làm con số này
nhỏ dần. Dữ liệu của đề tài có ba vấn đề làm việc học bị lệch. Bảng 2.1 tóm tắt từng vấn đề
và cách đề tài xử lý; các tiểu mục sau trình bày lần lượt.

**Bảng 2.1: Vấn đề của dữ liệu và cách xử lý**

| Vấn đề của dữ liệu | Cách xử lý | Mô hình chốt |
|---|---|---|
| Số tin giữa các ngành chênh lệch | Cross-Entropy có trọng số lớp theo số mẫu hiệu dụng (2.2), (2.3) | Dùng |
| Nhãn ngành không chắc chắn | Làm mịn nhãn (2.4) | Dùng |
| | Nhãn mềm, GCE, SCE, điều chỉnh logit | Đã thử, không dùng |
| Lương lệch phải | Biến đổi logarit (2.5) | Dùng |
| Vài tin bị đoán lương lệch rất xa | SmoothL1 (2.6) | Dùng |
| Số tin giữa các khoảng lương chênh lệch | Trọng số theo khoảng lương (2.7) | Dùng |

### 2.3.1. Số tin giữa các ngành chênh lệch

**Vấn đề.** Trong 21.801 tin huấn luyện, ngành kinh doanh có 3.606 tin, còn ngành nông nghiệp
chỉ có 118 tin, ít hơn 30,6 lần. Hàm mất mát phân loại là Cross-Entropy. Mô hình chia xác suất
cho 16 ngành, và bị phạt theo âm logarit của xác suất dành cho ngành ghi trên tin.

![(2.2)](../docs/bao-cao/cong-thuc-2-3-gon/cong-thuc-2-2-cross-entropy.png) (2.2)

Nếu mô hình chỉ tin 10 % vào ngành đúng, mức phạt là 2,303, nặng gấp 21,9 lần so với khi tin
90 %. Khi mỗi tin được tính như nhau, ngành đông tin chiếm phần lớn tổng lỗi, nên mô hình
nghiêng về các ngành đông.

**Cách xử lý.** Đề tài nhân mức phạt của mỗi tin với trọng số của ngành chứa tin đó. Trọng số
dựa trên số mẫu hiệu dụng. Các tin cùng ngành lặp lại thông tin của nhau, giống hỏi 100 người
cùng một nhóm thì nhiều câu trả lời trùng nhau. Vì vậy, thêm tin thì thông tin mới tăng chậm
dần. Ngành có số mẫu hiệu dụng càng nhỏ thì trọng số càng lớn. Trọng số sau đó được chia cho
mức trung bình trên các tin, để tổng mức phạt giữ nguyên độ lớn.

![(2.3)](../docs/bao-cao/cong-thuc-2-3-gon/cong-thuc-2-3-trong-so-lop.png) (2.3)

**Tác dụng.** Với hệ số 0,999, 118 tin nông nghiệp có giá trị như 111,4 tin, còn 3.606 tin
kinh doanh chỉ như 972,9 tin. Mỗi tin nông nghiệp có trọng số 6,405, gấp 8,74 lần một tin kinh
doanh (0,733). Chênh lệch ảnh hưởng giữa hai ngành giảm từ 30,6 lần xuống 3,5 lần.

### 2.3.2. Nhãn ngành không chắc chắn

**Vấn đề.** Ngành nghề chồng lấn nhau, nên một tin có thể hợp với hơn một ngành. Người mã hóa
nghề chuyên nghiệp cũng chỉ đồng ý với nhau khoảng 51 % ở mức chi tiết [23]. Nhóm tác giả
VietJobs nêu rằng nhãn gốc chồng lấn và được gán không nhất quán [13]. Ngoài ra, ngành trên
mỗi tin do người đăng tự chọn.

**Cách xử lý.** Đề tài dùng làm mịn nhãn. Thay vì dạy mô hình chắc chắn 100 % vào ngành ghi
trên tin, đáp án dạy giữ phần lớn xác suất cho ngành đó và chia đều một phần nhỏ cho mọi ngành.

![(2.4)](../docs/bao-cao/cong-thuc-2-3-gon/cong-thuc-2-4-lam-min-nhan.png) (2.4)

**Tác dụng.** Với hệ số làm mịn 0,05 và 16 ngành, ngành ghi trên tin nhận 95,3125 %, mỗi ngành
còn lại nhận 0,3125 %. Mô hình vẫn ưu tiên ngành ghi trên tin, nhưng không bị phạt nặng khi
dành một ít xác suất cho ngành gần nghĩa.

**Các cách đã thử.** Đề tài còn thử bốn cách khác. Cả bốn không được dùng trong mô hình chốt;
kết quả ở mục 4.6.

- *Nhãn mềm.* Cùng một tin có thể được đăng nhiều lần với ngành khác nhau. Nhãn mềm gom các tin
  có cùng tiêu đề, mô tả và yêu cầu, rồi dạy mỗi tin theo tỷ lệ ngành trong nhóm, ví dụ hai
  phần ba kinh doanh và một phần ba dịch vụ. Tuy nhiên, Cross-Entropy là một quy tắc chấm điểm
  chuẩn [27]: lỗi trung bình nhỏ nhất khi mô hình đoán đúng tỷ lệ thật. Vì vậy, khi dữ liệu đã
  có các bản lặp, nhãn thường cũng dẫn mô hình tới tỷ lệ đó; các nghiên cứu trước cũng thấy
  độ chính xác chỉ tăng ít [25], [26].
- *GCE (Generalized Cross-Entropy).* Cross-Entropy phạt rất nặng khi mô hình không tin vào nhãn
  ghi trên tin, nên một nhãn sai ép mô hình học thuộc cái sai. GCE đặt mức trần cho mức phạt
  của mỗi tin, để một nhãn sai không kéo mô hình đi quá xa.
- *SCE (Symmetric Cross-Entropy).* SCE cộng Cross-Entropy với một phần phạt theo chiều ngược
  lại: lượng xác suất mô hình dồn vào các ngành không ghi trên tin. Phần này cũng có mức trần.
  GCE và SCE dùng tham số mặc định của bài báo gốc.
- *Điều chỉnh logit.* Cách này không đổi quá trình học, chỉ đổi bước chọn đáp án: điểm của
  mỗi ngành được cộng thêm theo mức hiếm của ngành đó. Mô hình đã có trọng số lớp ở mục 2.3.1,
  nên đây là lần bù lệch thứ hai và có thể đẩy mô hình sang thiên vị ngành nhỏ.

### 2.3.3. Lương lệch phải

**Vấn đề.** Phần lớn tin có mức lương vừa phải, còn số ít tin có lương rất cao kéo dài phân bố
về bên phải. Trên dữ liệu v3, độ lệch của lương là 12,15; độ lệch bằng 0 nghĩa là phân bố cân
đối hai bên. Lương ở đây là lương trung điểm, tức mức giữa của khoảng lương công bố, tính bằng
triệu đồng mỗi tháng.

**Cách xử lý 1: biến đổi logarit.** Đề tài đổi lương sang thang logarit trước khi học. Thang này
so lương theo "gấp mấy lần" thay vì "hơn bao nhiêu tiền". Từ 10 lên 20 triệu và từ 50 lên 100
triệu đều là gấp đôi, nên trên thang mới hai khoảng này gần bằng nhau (0,65 và 0,68). Cộng thêm
1 để mức lương 0 vẫn tính được.

![(2.5)](../docs/bao-cao/cong-thuc-2-3-gon/cong-thuc-2-5-logarit.png) (2.5)

Mức 10 và 100 triệu cách nhau 90 triệu, nhưng sau biến đổi chỉ cách nhau 2,22. Độ lệch của
lương giảm từ 12,15 xuống 0,04.

**Cách xử lý 2: SmoothL1.** Dù đã đổi thang, vài tin vẫn có thể bị đoán lệch rất xa. Nếu phạt
theo bình phương sai lệch, các tin này chi phối việc học. SmoothL1 phạt theo bình phương khi sai
lệch nhỏ hơn một ngưỡng, và tăng đều theo độ lớn sai lệch khi vượt ngưỡng.

![(2.6)](../docs/bao-cao/cong-thuc-2-3-gon/cong-thuc-2-6-smoothl1.png) (2.6)

Đề tài dùng ngưỡng 0,1 trên thang logarit. Khi sai lệch tăng từ 0,5 lên 2, phạt bình phương
tăng 16 lần, còn SmoothL1 chỉ tăng 4,3 lần.

**Cách xử lý 3: trọng số theo khoảng lương.** Số tin cũng chênh lệch giữa các mức lương. Đề tài
chia lương thành bảy khoảng theo các mốc 6, 10, 15, 20, 30 và 50 triệu đồng. Trọng số của mỗi
khoảng tính theo cùng cách với trọng số ngành ở mục 2.3.1.

![(2.7)](../docs/bao-cao/cong-thuc-2-3-gon/cong-thuc-2-7-trong-so-khoang-luong.png) (2.7)

Khoảng từ 50 triệu trở lên ít tin nhất (269 tin) nhận trọng số 3,810. Khoảng 10 đến dưới 15
triệu nhiều tin nhất (8.684 tin) nhận 0,899. Với cùng một sai lệch, tin lương cao được tính
nặng gấp 4,24 lần. Mức phạt lương là trung bình có trọng số của SmoothL1 trên các tin có lương;
trên v3, tin nào cũng có lương.

Phần mất mát ngành và phần mất mát lương được cộng lại theo công thức (2.1) ở mục 2.2.3.

---

> **Nguồn số liệu:** `artifacts/eda/ch3-v3.json` (`class_counts.train`, `rows.train` = 21.801) ·
> `artifacts/eda/ch1-v3.json` (`salary_skew_raw` = 12,15, `salary_skew_log1p` = 0,04) ·
> `artifacts/eda/salary-bin-weights-train-v3.json` (`counts`, `sample_weights`) ·
> `artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/config.json` (`cw_mode` = effective,
> `cw_beta` = 0,999, `label_smoothing` = 0,05, `beta_sal` = 0,1, `alpha_sal` = 5) ·
> `src/vietjobs/dl/heads.py` (`class_weights`) · `src/vietjobs/dl/train_dl.py`
> (`compute_salary_bin_weights`, `NoisyLabelLoss`: GCE q = 0,7; SCE α = 0,1, β = 1, A = −4) ·
> `src/vietjobs/dl/train_mtl.py` (ghép hai loss, mặt nạ lương). Các ví dụ (21,9; 111,4; 972,9;
> 3,5; 0,65; 0,68; 2,22; 4,3) tính trực tiếp từ công thức với các giá trị trên.
