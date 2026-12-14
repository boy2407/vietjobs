# 053 — Rút gọn 2.3.1, 2.3.2 và thêm công thức

**Mục tiêu:** viết 2.3.1 (Cross-Entropy, trọng số lớp, làm mịn nhãn) và 2.3.2 (thang logarit, SmoothL1, trọng số
khoảng lương) ngắn và dễ hiểu hơn, mỗi khái niệm có một công thức rút gọn (2.2)–(2.6).

## Việc

- [x] Kiểm công thức và số với mã: `dl/heads.py` `class_weights` (effective, chuẩn hóa trung bình theo mẫu = 1),
      `dl/train_dl.py` `compute_salary_bin_weights` (mốc 0/6/10/15/20/30/50 triệu, β 0,999),
      `dl/train_mtl.py` (`log1p`, `SmoothL1Loss(beta)`, `CrossEntropyLoss(label_smoothing)`)
- [x] Nháp repo `docs/bao-cao/03-chuong-2-tong-quan.md` (779 → 659 từ; bản thứ hai theo yêu cầu "bình dân" 407 từ)
- [x] Tác giả duyệt (2026-12-14)
- [x] Ghi lên Doc, đối chiếu (Rule 15)

## Nhật ký

- 2026-12-14 — Nháp. Số mẫu hiệu dụng là phương pháp của Cui et al. (CVPR 2019, theo docstring mã) nhưng danh
  mục tài liệu chưa có mục này; chưa thêm vì chưa đọc bài.
- 2026-12-14 — Tác giả muốn công thức "đẹp, dễ nhìn": vẽ 5 ảnh (2.2)–(2.6) bằng
  `docs/bao-cao/cong-thuc-2-3-binh-dan/ve_cong_thuc.py` (toán STIX, chữ Times New Roman để có dấu tiếng Việt,
  300 dpi, cột điều kiện thẳng hàng). Ngưỡng SmoothL1 đổi ký hiệu thành δ để khỏi trùng β = 0,999 của (2.3).
  Lưu ý: ngày 2026-12-07 tác giả từng bỏ 6 ảnh công thức (T36) để tả bằng lời; lần này tác giả yêu cầu thêm lại.
- 2026-12-14 — Ghi lên Doc. Sao lưu trước khi ghi: `1dvBG_eMBtIZ-LjgYZvxOXY-vBrfGN2rZWL98MBq-5sE`. Doc tạm chứa ảnh
  (lấy contentUri, không đổi quyền chia sẻ): `1Tsz2Zzer86OE5s9VUrI_ospIpfiI2XLVoL1l2a3uktg`, giữ lại chờ tác giả cho xóa.
  Thay thân 2.3.1 và 2.3.2 (requiredRevisionId), năm công thức là bảng 1×2 không viền (ảnh giữa, số (2.x) phải,
  cột 391/60 pt, ảnh 0,2 pt/px). Nhãn "Trọng số lớp.", "Làm mịn nhãn.", "Trọng số theo khoảng lương." để chữ thường
  như Doc cũ, repo bỏ in đậm cho khớp. Đối chiếu: 11 đoạn 2.3.1–2.3.2 trên Doc khớp repo; xem PDF
  `outputs/t053-kiem-tra.pdf` trang in 13–14, năm công thức hiển thị đúng. Còn lại: Bảng 2.1 vẫn ghi "Trọng số lớp
  theo số mẫu hiệu dụng", thuật ngữ này không còn được giải thích trong 2.3.1 (chờ tác giả quyết).
