# T27 — Đo lại phân tích dữ liệu trên dữ liệu sạch v3 (Rule 8 mới)

Rule 8 đổi ngày 2026-11-30: số mô tả đo trên `splits-sal17-11c` (train+dev+test, 30.279 tin).

- [ ] `scripts/analyze_data.py` đọc v3 thay cho `data/raw/VietJobs.csv`
- [ ] Chạy lại, vẽ lại hình `docs/figures/eda/`
- [ ] Viết lại `docs/05-phan-tich-du-lieu.md` và `docs/bao-cao/04-chuong-3-phuong-phap.md` §3.5
- [ ] Sửa các câu nhắc "47.707" làm phạm vi phân tích mô tả

**Xong khi:** chữ và hình cùng một lần chạy trên v3; `pytest -q` xanh.

## Nhật ký
- 2026-11-30: tạo từ T26.
- 2026-12-02: số Ch1 đo tạm trên v3 vào `artifacts/eda/ch1-v3.json` (lệch lớp, skew, tỷ lệ khoảng, eta², ví dụ tiêu đề); T27 phải tái sinh các số này từ `analyze_data.py`.
