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

## 3. Bảng so sánh

| | v2 | v3 |
|---|---|---|
| train / dev / test | 34.354 / 3.812 / 9.541 | 21.801 / 2.422 / 6.056 |
| Tổng | 47.707 | 30.279 |
| Số lớp (mỗi split) | 16 | 16 |
| Tỉ lệ công bố lương (train / dev / test / tổng) | 71,67 % / 70,78 % / 70,99 % / 71,46 % | 100 % ở mọi split |
| Số tin có lương | 34.093 | 30.279 |
| `salary_mid` trung bình (triệu) | 15,575 | 15,567 |
| p10 / p25 / trung vị / p75 / p90 / p99 | 8,0 / 10,5 / 13,5 / 17,5 / 25,0 / 50,0 | 8,5 / 10,5 / 13,5 / 17,5 / 25,0 / 50,0 |
| `salary_mid` trung bình train / test | 15,531 / 15,773 | 15,493 / 15,861 |
| Số từ trung vị chuỗi bài lương (chưa tách từ / đã tách từ) | 201 / 161 | 315 / 265 |
| p90 số từ chuỗi bài lương (chưa tách từ) | 352 | 474,2 |

Lương đo trên các tin có lương của cả ba split. Số từ = số token tách theo khoảng trắng.
*[đo T31]*; số hàng còn khớp `data/processed/manifest.json` và `splits-sal17/build_meta.json`.

**Phân bố 16 lớp** (tổng ba split, % số tin; *[đo T31]*):

| Lớp | v2 (n) | v2 % | v3 (n) | v3 % |
|---|---|---|---|---|
| kinh_doanh_bán_hàng_chăm_sóc_khách_hàng | 8.213 | 17,22 | 5.286 | 17,46 |
| sản_xuất_lao_động_phổ_thông_cơ_khí | 6.341 | 13,29 | 3.917 | 12,94 |
| marketing_truyền_thông_quảng_cáo_nội_dung | 5.947 | 12,47 | 3.987 | 13,17 |
| tài_chính_kế_toán_ngân_hàng_bảo_hiểm | 5.454 | 11,43 | 3.620 | 11,96 |
| du_lịch_nhà_hàng_khách_sạn_dịch_vụ | 4.198 | 8,80 | 2.646 | 8,74 |
| thiết_kế_nghệ_thuật_giải_trí_truyền_hình_báo_chí | 3.406 | 7,14 | 2.150 | 7,10 |
| nhân_sự_hành_chính_pháp_chế_tư_vấn | 3.210 | 6,73 | 1.957 | 6,46 |
| xây_dựng_kiến_trúc_bất_động_sản | 2.809 | 5,89 | 1.813 | 5,99 |
| công_nghệ_thông_tin_kỹ_thuật_số | 1.903 | 3,99 | 1.001 | 3,31 |
| logistics_vận_tải_chuỗi_cung_ứng | 1.811 | 3,80 | 1.130 | 3,73 |
| kỹ_thuật_điện_điện_tử_viễn_thông | 1.236 | 2,59 | 806 | 2,66 |
| giáo_dục_đào_tạo_nghiên_cứu | 1.165 | 2,44 | 765 | 2,53 |
| y_tế_dược_chăm_sóc_sức_khỏe_công_nghệ_sinh_học | 963 | 2,02 | 605 | 2,00 |
| ngôn_ngữ_dịch_thuật | 384 | 0,80 | 222 | 0,73 |
| nhóm_nghề_khác | 345 | 0,72 | 191 | 0,63 |
| nông_nghiệp_năng_lượng_môi_trường | 322 | 0,67 | 183 | 0,60 |

## 4. Vì sao điểm `test` không so được, và thước đo chung

1. **Khác tập tin.** v3 chia lại cả kho (AGENTS.md Rule 5 mục 7): `test` v3 là 6.056 tin
   chọn lại từ 30.279 tin, `test` v2 là 9.541 tin chọn từ 47.707. Hai tập không phải tập
   con của nhau. 23.578 `group_id` có mặt ở cả hai bộ *[đo T31]*, nên một tin có thể
   nằm ở `train` bên này và `test` bên kia.
2. **Khác độ khó.** v3 đã bỏ 5.220 dòng xung đột nhãn — đúng loại tin khó nhất cho
   bài `category` — và mọi tin không lương.
3. **Khác số tin chấm lương.** v2 chấm lương trên 6.773 tin có lương của `test`;
   v3 trên 6.056 (`metrics_test.json`, khóa `metrics_sal.n`).
4. **Khác đầu vào.** v3 đọc thêm 8 trường (§2).
5. Rule 5 mục 7 cấm so số v3 với các dòng đo trên `splits/`.

**Thước đo chung còn lại: ext37k** (`docs/10-danh-gia-ngoai.md`). Không dòng nào của 37K
vào huấn luyện ở cả hai đời. Hai giới hạn:

- **Số tin lệch nhẹ:** run v2 chấm 6.111 tin lương / 2.812 tin strict; run v3 chấm
  6.114 / 2.814 (`external_37k/metrics.json`, khóa `metrics_sal.n`,
  `metrics_cat_strict.n`). Khử trùng với dữ liệu của ta (§2.1 của docs/10) chạy trên
  hai bộ chia khác nhau.
- **ext37k chỉ có 3 cột**, không có 8 trường phụ (docs/10 §4.1, dòng 258). Mô hình v3 vì
  vậy đọc ngoài phân bố lúc train. Đo ở T30: bỏ 8 trường trên dev v3, CafeBERT MTL RNN
  MAE 3,508 → 5,992 (`tasks/T30-mtl-rnn-h256.md` dòng 28). So ext37k giữa hai đời là so
  được, nhưng phần chênh không chỉ do dữ liệu train.

## 5. Run CafeBERT hai đời

Nguồn: `artifacts/<run_id>/config.json`, `metrics_test.json`, `external_37k/metrics.json`.
F1 = `f1_macro`; ext F1 = `metrics_cat_strict.f1_macro`. Số `test` hai đời **không so được** (§4).

| Đời | run_id | head | hidden | conv | chunked | max_len | device | test F1 | test MAE | ext F1 | ext MAE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v2 | `dl-cat-cafebert-rnn-last4-cweff999-ls05-s42` | rnn | 100 | 50 | — | 512 | cuda | ⛔ chưa chấm | — | ⛔ | — |
| v2 | `dl-sal-cafebert-rnn-last4-b01-cw-s42-v2` | rnn | 100 | 50 | — | 512 | cuda | — | 4,112 | — | 5,220 |
| v2 | `dl-mtl-caf-dense-last4-cw-s42-v2` | dense | 256 | 64 | — | 512 | cuda | 0,6153 | 4,354 | 0,5330 | 5,278 |
| v2 | `dl-mtl-caf-rnn-b01-cw-s42-v2` | rnn | 256 | 64 | — | 512 | cuda | 0,6278 | 3,923 | 0,6090 | 5,215 |
| v3 | `dl-cat-cafebert-dense-sal17chunk-s42` | dense | 256 | 64 | có | 512 | cpu | 0,6171 | — | 0,5225 | — |
| v3 | `dl-sal-cafebert-dense-sal17chunk-s42` | dense | 256 | 64 | có | 512 | cpu | — | 4,328 | — | 5,772 |
| v3 | `dl-mtl-cafebert-dense-sal17chunk-s42` | dense | 256 | 64 | có | 512 | cpu | 0,6161 | 4,296 | 0,5177 | 5,138 |
| v3 | `dl-cat-cafebert-rnn-sal17chunk-s42` | rnn | 100 | 50 | có | 512 | cuda | 0,6314 | — | 0,6296 | — |
| v3 | `dl-sal-cafebert-rnn-sal17chunk-s42` | rnn | 100 | 50 | có | 512 | cuda | — | 3,961 | — | 6,600 |
| v3 | `dl-mtl-cafebert-rnn-sal17chunk-s42` | rnn | 100 | 50 | có | 512 | cuda | 0,6174 | 3,932 | 0,6206 | 7,311 |

v3 còn bản Dense không cắt đoạn `*-sal17-s{42..46}` và 5 seed cho mỗi Dense (T23-train-lai).

**Khác nhau ngoài dữ liệu** (đọc config.json):

- **MTL RNN:** v2 `hidden 256 / conv_channels 64 / patience 12`; v3 `hidden 100 / conv 50`.
  Đây là lý do T30 chạy lại v3 ở 256/64.
- **Cắt đoạn:** mọi run v3 `-sal17chunk` có `chunked: true` (chuỗi dài hơn 512 token được
  cắt thành nhiều đoạn thay vì cắt bỏ); run v2 không có khóa này.
- **Device:** Dense v3 train trên `cpu`; Dense MTL v2 trên `cuda`.
- **Patience / epochs:** RNN đơn nhiệm v2 `epochs 40 / patience 8`; v3 `epochs 80 / patience 12`.
  MTL Dense v2 `patience 15`; v3 `12`.
- **`last4`:** run cat RNN v2 không ghi khóa này (`None`), mọi run v3 `true`.
- **Họ văn bản:** cat v3 ghi `family: masked` (đọc chuỗi che lương có 8 trường); cat v2 đọc
  bản không che.
- Giống nhau: `max_len 512`, `cw_mode effective / cw_beta 0.999` cho cat và MTL,
  `inverse / 0.9999` cho sal, `label_smoothing 0.05` cho cat/MTL, `alpha_sal 5.0`, `beta_sal 0.1` (MTL).

## Nhật ký

| Ngày | Ai | Việc |
|---|---|---|
| 2026-12-02 | Claude | Đọc script dựng v3, đo hai bộ (chỉ đọc), đọc config 10 run CafeBERT. Không ghi vào `data/`, không chấm test |
