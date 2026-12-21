# Dàn ý mục 3.3.6. Mức độ bất nhất nhãn ngành trên tập train (đề xuất)

Nguồn: không đọc được MỤC LỤC của Google Doc ngày 2026-12-21 (lệnh `gws` báo token hết hạn). Đề mục lấy theo yêu cầu của tác giả. Các ý tìm trong repo và trong lần chạy `scripts/ir_train.py` ngày 2026-12-21.

Lưu ý về đề mục: trên Doc, 3.3.6 hiện là "Từ đặc trưng của tiêu đề theo ngành" (`docs/bao-cao/04-chuong-3-phuong-phap.md`). Tác giả chọn một trong hai cách: đặt mục này thành 3.3.7, hoặc đổi số mục từ đặc trưng.

Cách sửa: giống `chuong-3.md`. Xóa, thêm, kéo hoặc sửa dòng ý. Ghi "> Hướng: ..." dưới đề mục.

> Cảnh báo về ý đã bỏ: `chuong-3.md` có ghi "Không bao giờ ghi lại: nhóm tin giống nhau trên 11 cột nhưng khác nhãn (507 nhóm / 1.034 tin)". Các ý [3.3.6-6] và [3.3.6-7] dưới đây đo lại đúng nội dung đó, nhưng bằng cách tính IR. Tác giả xóa hai ý này nếu vẫn giữ quyết định cũ.

## 3.3.6. Mức độ bất nhất nhãn ngành trên tập train

- [3.3.6-1] Phạm vi đo là train của lược đồ v3, gồm 21.801 tin. Không đọc dev và test. Không bỏ tin trùng trước khi đo. Cả bốn cấu hình dùng cùng 21.801 tin. — nguồn: artifacts/eda/ir-train.json (`checks.same_n_all`)
- [3.3.6-2] Phương pháp là tỷ lệ bất nhất của Liu và Setiono [24]. Tin được gom thành một nhóm khi các trường của cấu hình giống hệt nhau sau tiền xử lý. Không dùng so khớp mờ hay độ tương đồng ngữ nghĩa. Mỗi nhóm g đóng góp N_g − max_c n_{g,c} tin bất nhất. IR = tổng số tin bất nhất / N. Trần accuracy thực nghiệm = 1 − IR. Nhóm chỉ có một tin vẫn được tính vào N. — nguồn: scripts/ir_train.py
- [3.3.6-3] Văn bản dùng đúng quy trình hiện có. Ba trường chính là bản đã tách từ (`job_title_seg`, `description_seg`, `requirements_seg`), giống chuỗi trong `dl/text.build_text`. Tám trường phụ lấy từ cột `*_masked`, chỉ chuẩn hóa khoảng trắng. — nguồn: src/vietjobs/dl/text.py, scripts/build_sal17_11c_split.py
- [3.3.6-4] [Bảng mới] Bốn cấu hình trường:

  | Cấu hình | Số nhóm | Nhóm 1 tin | Nhóm ≥ 2 tin | Tin trong nhóm ≥ 2 | Tỷ lệ | Nhóm > 1 nhãn | Tin bất nhất | IR | Trần accuracy |
  |---|---|---|---|---|---|---|---|---|---|
  | 1. Tiêu đề | 7.957 | 4.285 | 3.672 | 17.516 | 0,8034 | 3.038 | 6.578 | 0,3017 | 0,6983 |
  | 2. + mô tả | 15.702 | 10.957 | 4.745 | 10.844 | 0,4974 | 4.006 | 4.684 | 0,2149 | 0,7851 |
  | 3. + yêu cầu | 16.410 | 12.068 | 4.342 | 9.733 | 0,4464 | 3.665 | 4.187 | 0,1921 | 0,8079 |
  | 4. 11 trường | 21.154 | 20.528 | 626 | 1.273 | 0,0584 | 524 | 536 | 0,0246 | 0,9754 |

  — nguồn: artifacts/eda/ir-train.csv (họ `A_category`)
- [3.3.6-5] [Hình mới] Hình `ir-01-ti-le-bat-nhat.png` vẽ IR theo cấu hình. Hình `ir-02-ty-le-mau-nhom-lon.png` vẽ tỷ lệ tin thuộc nhóm từ hai tin trở lên. — nguồn: docs/figures/ir-01-ti-le-bat-nhat.png, docs/figures/ir-02-ty-le-mau-nhom-lon.png
- [3.3.6-6] Cấu hình 3 tái lập đúng số đã dùng ở mục 4.6: IR 0,1921, trần 0,8079. Gom theo bộ ba trường hay theo chuỗi đã nối bằng " . " đều cho cùng 16.410 nhóm. — nguồn: artifacts/eda/ir-train.json (`exp3_joined_string_as_t24`), artifacts/eda/t24-ceiling.json
- [3.3.6-7] Ba phép kiểm tra đều đạt. IR không tăng khi thêm trường (0,3017 → 0,2149 → 0,1921 → 0,0246). Trần + IR = 1 ở mọi dòng. Cùng một tập tin ở mọi cấu hình. — nguồn: artifacts/eda/ir-train.json (`checks`)
- [3.3.6-8] Thêm trường thì nhóm vỡ nhỏ ra, nên ít cặp tin trùng hơn để lộ ra sự bất nhất. Tỷ lệ tin thuộc nhóm ≥ 2 giảm từ 0,8034 xuống 0,0584. IR giảm vì đo được ít hơn. Không phải nhãn tốt hơn. — nguồn: artifacts/eda/ir-train.csv
- [3.3.6-9] Lý do chọn ba trường chính: chúng nói tin tuyển người làm việc gì. Tám trường phụ (địa điểm, bằng cấp, kỹ năng, ngôn ngữ, kinh nghiệm, giờ làm, hình thức, phúc lợi) gần như duy nhất cho mỗi tin. Ở 11 trường, 20.528 trên 21.154 nhóm chỉ có một tin. Vì vậy cấu hình 11 trường gần như không còn nhóm để so nhãn. — nguồn: artifacts/eda/ir-train.csv
- [3.3.6-10] Hai mức trần cần tách bạch. 0,8079 là trần cho mô hình chỉ đọc ba trường chính. 0,9754 là trần cho mô hình đọc đủ 11 trường, tức chuỗi của mô hình chốt. Theo đúng chuỗi mô hình chốt đọc (họ `masked`, `build_text`), trần là 0,9745 (IR 0,0255). — nguồn: artifacts/eda/ir-train.csv (họ `B_model_input`, Exp4)
- [3.3.6-11] IR là số tin tối thiểu phải đoán sai trên train. IR không phải tỷ lệ nhãn sai: tin sai nhãn nằm trong nhóm một tin thì không lộ ra. IR không phải sai số Bayes vì nó đo trên chính train, gom theo chuỗi giống hệt. IR cũng không phải độ lệch của mô hình. — nguồn: scripts/ir_train.py (định nghĩa)
- [3.3.6-12] Trần này là trần accuracy, không phải trần macro-F1. Macro-F1 của cách đoán đa số đổi theo cách phá hòa: 0,8133 hoặc 0,7879. — nguồn: artifacts/eda/t24-ceiling.json
