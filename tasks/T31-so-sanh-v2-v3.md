# T31 — So sánh hai bộ dữ liệu v2 và v3

**Mục tiêu:** mô tả bằng số đo khác nhau giữa v2 (`data/processed/splits/`) và v3
(`data/processed/splits-sal17-11c/`). Chỉ đọc và đo; không sửa dữ liệu, không train,
không chấm mô hình trên `test` (chỉ đếm hàng và đọc nhãn, Rule 8).

Lưu ý tên: hậu tố `-v2` trong run_id (vd. `dl-mtl-caf-rnn-b01-cw-s42-v2`) là phiên bản
hàm mất mát của T17, **không** phải dữ liệu v2.

**Lệnh đo:** `PYTHONPATH=src .venv/bin/python <scratchpad>/m.py` — đọc `data/raw/VietJobs.csv`
qua `dataset.load_raw`, ba CSV của mỗi bộ, và dựng chuỗi bằng `dl/text.build_text`
(không ghi tệp nào). Dưới đây gọi là *[đo T31]*.

- [x] Bước dựng v3 và số tin bỏ mỗi bước
- [x] Chuỗi đầu vào hai bên, 2 tin ví dụ
- [x] Bảng so sánh v2/v3
- [x] Vì sao `test` không so được, thước đo chung
- [x] Run CafeBERT hai đời và khác biệt config

**Xong khi:** năm mục dưới đây có số và nguồn.

---

## 1. Chuỗi bước từ file gốc đến v3

| Bước | Script | Còn lại | Bỏ |
|---|---|---|---|
| File gốc | `data/processed/manifest.json` (`source_rows`) | 48.092 | — |
| Bỏ trùng chính xác `drop_duplicates()` | `build_sal17_split.py:25`, manifest `dropped_exact_duplicates` | 47.707 | 385 |
| Bỏ **mọi dòng** thuộc nhóm trùng đủ 17 cột (trừ `category`) mà khác nhãn | `build_sal17_split.py:26-29`, `build_meta.json` `dropped_17col_conflict` | — | 5.220 |
| Giữ `salary_disclosed == 1` | `build_sal17_split.py:28-29` | 30.279 | 12.208 |
| `clean` + `two_stage_split` (seed 20260826, 8:2 rồi 9:1) | `build_sal17_split.py:32-33`, `build_meta.json` | 30.279 (21.801 / 2.422 / 6.056) | 0 |

- Hai bộ lọc chạy **song song trên cùng 47.707 dòng**, không nối tiếp. 5.220 dòng xung đột
  gồm 3.814 dòng có lương và 1.406 dòng không lương. 12.208 là số dòng không xung đột nhưng
  không công bố lương. 47.707 − 5.220 − 12.208 = 30.279. *[đo T31]*
- Cỡ nhóm xung đột (dòng): nhóm 2 dòng 4.576, nhóm 3 dòng 597, nhóm 4 dòng 40, nhóm 7 dòng 7. *[đo T31]*
- **Che lương thêm** (`mask_sal17_extra.py:23-24`): 7 trường `location_raw`,
  `qualifications_text`, `technical_skills_text`, `languages_text`, `experience_raw`,
  `working_hours`, `contract_type` → cột `*_masked`. Đo trên v3: chỉ `working_hours` đổi,
  2 dòng ở train; 6 trường còn lại đổi 0 dòng. Trường thứ 8, `benefits_masked`, đã có từ
  `dataset.clean`; nó khác bản gốc ở 2.607 / 250 / 773 dòng (train/dev/test). *[đo T31]*
- **Nối chữ** (`build_sal17_11c_split.py:31-34, 68-73`): 8 trường đã che được viết thành
  `Địa điểm: … . Bằng cấp: … . Kỹ năng: … . Ngôn ngữ: … . Kinh nghiệm: … . Giờ làm: … .
  Hình thức: … . Phúc lợi: …`, nối vào cuối `requirements_masked` và
  `requirements_masked_seg` (trường trống thì bỏ). Số dòng và nhãn không đổi.

## 2. Văn bản mô hình đọc

| | v2 | v3 |
|---|---|---|
| Bài `category` | `job_title_seg`, `description_seg`, `requirements_seg` (bản **chưa** che) | cùng chuỗi `masked` với bài lương (config `family: masked`) |
| Bài `salary` | `job_title_masked_seg`, `description_masked_seg`, `requirements_masked_seg` | ba cột đó, nhưng `requirements_masked_seg` đã có thêm 8 trường |
| Nguồn | `dl/text.py:19`, `features.resolve_column` | `build_sal17_11c_split.py:13`, `artifacts/dl-cat-cafebert-*-sal17*/config.json` |

**Ví dụ 1** — `group_id 0001b52dd0d18960`, marketing, lương 15 triệu. Đầu chuỗi giống nhau ở
hai bên (`Chuyên Viên Thiết Kế Slide PowerPoint Bài Giảng . Thiết kế tài liệu bài giảng…`).
v2 kết thúc ở `…Nhanh nhẹn, chủ động.` v3 nối thêm:
`. Địa điểm: hà nội . Bằng cấp: tốt nghiệp các trường về đồ họa, thiết kế, mỹ thuật ; … .
Kỹ năng: adobe illustrator ; adobe photoshop ; adobe indesign . Kinh nghiệm: 2 năm .
Giờ làm: Thứ 2 - Thứ 6 (từ 08:30 đến 17:30), … . Hình thức: Toàn thời gian .
Phúc lợi: đóng bhxh, bhyt … gói đào tạo phát triển năng lực tổng trị giá lên tới <SALARY>`.

**Ví dụ 2** — `group_id 024db23a1e681fba`, sản xuất, lương 18,5 triệu. v2 kết thúc ở
`…Tiếng Trung Thành thạo`. v3 nối thêm: `. Địa điểm: bắc ninh . Bằng cấp: tốt nghiệp đại học .
Kỹ năng: tiếng trung thành thạo . Ngôn ngữ: tiếng trung . Kinh nghiệm: 1 năm .
Giờ làm: Thứ 2 - Thứ 7 (từ 08:00 đến 17:00) . Hình thức: Toàn thời gian .
Phúc lợi: được đóng bhxh ; nghỉ lễ theo quy định … ; cơ hội thăng tiến ; …`
*[đo T31; chuỗi chưa tách từ, `segmented=False`]*

