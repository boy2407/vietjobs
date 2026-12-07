# T36 — Nháp mục 2.3 (bản chỉ bằng lời)

Bản nháp chờ tác giả duyệt, chưa ghi lên Google Doc. Thay bản đang có trên Doc
(`T36-nhap-muc-2-3-gon.md`): bỏ 6 hình công thức (2.2)–(2.7), tả hai hàm mất mát và các trọng số
đi kèm bằng lời, theo cách các khóa luận tham khảo viết. Gộp ba tiểu mục thành hai, theo hai đầu
ra của mô hình. Công thức duy nhất còn dẫn là (2.1) ở mục 2.2.3.

---

## 2.3. Hàm mất mát và cách làm mượt dữ liệu trước khi học

Hàm mất mát là con số đo mô hình đoán sai nhiều hay ít. Mô hình học bằng cách làm con số này
nhỏ dần. Mô hình của đề tài có hai đầu ra, nên dùng hai hàm mất mát: Cross-Entropy cho ngành và
SmoothL1 cho lương. Dữ liệu lại lệch ở cả hai phía, nên mỗi hàm đi kèm một bộ trọng số. Bảng 2.1
tóm tắt.

**Bảng 2.1: Hàm mất mát và trọng số đi kèm**

| Đầu ra | Vấn đề của dữ liệu | Hàm mất mát | Trọng số và xử lý đi kèm |
|---|---|---|---|
| Ngành | Số tin giữa các ngành chênh lệch 30,6 lần | Cross-Entropy | Trọng số lớp theo số mẫu hiệu dụng; làm mịn nhãn 0,05 |
| Lương | Lương lệch phải, vài tin lương rất cao | SmoothL1, ngưỡng 0,1 | Đổi lương sang thang logarit; trọng số theo bảy khoảng lương |

### 2.3.1. Phân loại ngành: Cross-Entropy và trọng số lớp

**Cross-Entropy.** Với mỗi tin, mô hình chia xác suất cho 16 ngành. Cross-Entropy phạt theo xác
suất mô hình dành cho ngành ghi trên tin: xác suất càng thấp thì phạt càng nặng, và nặng lên rất
nhanh. Nếu mô hình chỉ tin 10 % vào ngành đúng, mức phạt là 2,303. Mức này gấp 21,9 lần so với khi
tin 90 %.

**Vấn đề.** Trong 21.801 tin huấn luyện, ngành kinh doanh có 3.606 tin, còn ngành nông nghiệp
chỉ có 118 tin, ít hơn 30,6 lần. Khi mỗi tin được tính như nhau, ngành đông tin chiếm phần lớn
tổng lỗi, nên mô hình nghiêng về các ngành đông.

**Trọng số lớp.** Đề tài nhân mức phạt của mỗi tin với trọng số của ngành chứa tin đó. Ngành càng
ít tin thì trọng số càng lớn. Trọng số không tính thẳng theo số tin mà theo số mẫu hiệu dụng: các
tin cùng ngành lặp lại thông tin của nhau, giống hỏi 100 người cùng một nhóm thì nhiều câu trả lời
trùng nhau, nên thêm tin thì thông tin mới tăng chậm dần. Khi hệ số bằng 0,999 thì 118 tin nông
nghiệp có giá trị như 111,4 tin, còn 3.606 tin kinh doanh chỉ như 972,9 tin. Một tin nông nghiệp
nhận trọng số 6,405. Một tin kinh doanh nhận 0,733. Chênh lệch ảnh hưởng giữa hai ngành giảm từ
30,6 lần xuống 3,5 lần. Các trọng số được chia cho mức trung bình để tổng mức phạt giữ nguyên độ
lớn.

**Làm mịn nhãn.** Ngành nghề chồng lấn nhau: người mã hóa nghề chuyên nghiệp cũng chỉ đồng ý với
nhau khoảng 51 % ở mức chi tiết [20], và nhãn gốc của VietJobs được gán không nhất quán [13]. Vì
vậy đề tài không dạy mô hình chắc chắn 100 % vào ngành ghi trên tin. Ngành đó giữ 95,3125 % xác
suất. Phần còn lại chia đều cho mọi ngành. Mô hình vẫn ưu tiên ngành ghi trên tin, nhưng không bị
phạt nặng khi dành một ít xác suất cho ngành gần nghĩa. Đề tài còn thử bốn cách khác cho nhãn
không chắc chắn (nhãn mềm, GCE, SCE, điều chỉnh logit); cả bốn không được dùng, kết quả ở mục 4.6.
Riêng với nhãn mềm, Cross-Entropy là một quy tắc chấm điểm chuẩn [21]: lỗi trung bình nhỏ nhất khi
mô hình đoán đúng tỷ lệ thật. Vì vậy, khi dữ liệu đã có các bản lặp của cùng một tin, nhãn một
ngành cũng dẫn mô hình tới tỷ lệ ngành của nhóm; các nghiên cứu trước cũng thấy độ chính xác chỉ
tăng ít [22], [23].

### 2.3.2. Dự đoán lương: SmoothL1 và trọng số theo khoảng lương

**Vấn đề.** Phần lớn tin có mức lương vừa phải, còn số ít tin có lương rất cao kéo dài phân bố về
bên phải. Trên dữ liệu v3, độ lệch của lương là 12,15. Độ lệch bằng 0 nghĩa là phân bố cân đối hai
bên.

**Đổi sang thang logarit.** Trước khi học, lương được đổi sang thang logarit. Thang này so lương
theo "gấp mấy lần" thay vì "hơn bao nhiêu tiền": từ 10 lên 20 triệu và từ 50 lên 100 triệu đều
là gấp đôi, nên trên thang mới hai khoảng này gần bằng nhau (0,65 và 0,68). Độ lệch của lương
giảm từ 12,15 xuống 0,04. Khi báo kết quả, dự đoán được đổi ngược về triệu đồng.

**SmoothL1.** SmoothL1 đo khoảng cách giữa lương đoán và lương thật trên thang logarit. Đây là một dạng
của hàm mất mát Huber [8]. Khi sai
lệch nhỏ hơn ngưỡng 0,1 thì mức phạt tăng theo bình phương, nên mô hình được tinh chỉnh kỹ ở gần
đáp án. Khi sai lệch vượt ngưỡng, mức phạt chỉ tăng đều theo độ lớn sai lệch, nên vài tin bị đoán
lệch rất xa không chi phối việc học. Khi sai lệch tăng từ 0,5 lên 2 thì phạt bình phương tăng 16
lần, còn SmoothL1 chỉ tăng 4,3 lần.

**Trọng số theo khoảng lương.** Số tin cũng chênh lệch giữa các mức lương. Đề tài chia lương thành
bảy khoảng theo các mốc 6; 10; 15; 20; 30 và 50 triệu đồng, rồi tính trọng số mỗi khoảng theo cùng
cách với trọng số ngành ở mục 2.3.1. Khoảng từ 50 triệu trở lên ít tin nhất (269 tin) nhận trọng
số 3,810. Khoảng 10 đến dưới 15 triệu nhiều tin nhất (8.684 tin) nhận 0,899. Với cùng một sai
lệch, tin lương cao được tính nặng gấp 4,24 lần.

Phần mất mát ngành và phần mất mát lương được cộng lại theo công thức (2.1) ở mục 2.2.3.

---

> **Nguồn số liệu:** `artifacts/eda/ch3-v3.json` (`class_counts.train`, `rows.train` = 21.801) ·
> `artifacts/eda/ch1-v3.json` (`salary_skew_raw` = 12,15, `salary_skew_log1p` = 0,04) ·
> `artifacts/eda/salary-bin-weights-train-v3.json` (`counts`, `sample_weights`) ·
> `artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/config.json` (`cw_mode` = effective,
> `cw_beta` = 0,999, `label_smoothing` = 0,05, `beta_sal` = 0,1) · `src/vietjobs/dl/heads.py`
> (`class_weights`) · `src/vietjobs/dl/train_dl.py` (`compute_salary_bin_weights`). Các ví dụ
> (2,303; 21,9; 111,4; 972,9; 3,5; 95,3125; 0,65; 0,68; 16; 4,3) tính trực tiếp từ công thức với
> các giá trị trên, như bản `T36-nhap-muc-2-3-gon.md`.
