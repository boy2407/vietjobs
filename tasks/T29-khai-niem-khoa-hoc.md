# T29 — course concepts (bias/variance, mismatch, orthogonalization…) written into the thesis

**Goal.** Cover the 12 course topics and 8 data points from the supervisor's checklist in
`docs/bao-cao/`, and keep a presentation summary. Opened 2026-12-02 at the author's request.

- [x] Gap audit of `docs/bao-cao/` against the checklist
- [x] Measure on v3 (read-only): class share per split, χ², PSI, rows/group, best epoch vs last epoch, seed spread
- [x] Summary `docs/bao-cao/tom-tat-thuyet-trinh.md` + the author's Google Doc
- [ ] Ch.3 §3.4: v3 split + class-share-per-split table + mismatch cause (rows/group)
- [ ] Ch.3 §3.2: label-conflict groups (T24 numbers)
- [ ] Ch.4: new bias–variance section; name data mismatch in §4.8; orthogonalization in §3.8.3; human-level `⛔`
- [ ] Ch.2 §2.3 / Ch.4: transfer-learning comparison; Ch.5 §5.2: end-to-end choice
- [x] Coordinate with T25: write into the thesis Google Doc (`18Dee72O…`), not `docs/bao-cao/`

**Done when** every checklist topic has a section or a `⛔` line in the thesis, each number with its source.

## Log
- 2026-12-02 — measured: train 1.43 rows/group vs dev 1.00 / test 1.02 (repost groups land in train);
  χ² 414.4 p<0.001, PSI train–dev 0.074; dev F1 drops 0.01–0.015 from best to last epoch; seed std 0.002–0.006.
  Summary written to markdown and Google Doc. Chapter edits not started (T25 restructuring in progress).
- 2026-12-02 — author approved the Google Doc outline. Topics go into it chapter by chapter
  (Ch.2 new §2.4 + paragraphs in 2.1/2.2; Ch.3 §3.2 label conflicts, §3.4 split-shift table; Ch.4 when built).
  One chapter per turn, stop for the author's review before the next.
- 2026-12-02 — Ch.2 written in the thesis Doc (backup copy `14wdAUDripR3ammNmlB_7uIYm7dGEmIFuWtY3gVDORWs`):
  transfer-learning paragraph in 2.1, end-to-end paragraph in 2.2, new 2.4 with five subsections and
  equations (2.1)–(2.6), no new references. The five 2.4.x headings sit at list level 1; the author
  presses Tab on each to make them 2.4.1–2.4.5 (the Docs API cannot set list nesting). Waiting for review.
- 2026-12-02 — review fixes on the Doc: Ch.2 opening now names 2.4; 2.4.5 second paragraph shortened (no repeat of 2.4.3); added unnumbered H1 "PHỤ LỤC" before Phụ lục B so it leaves Ch.3. Open: where the proposed model is presented (author to decide).
<<<<<<< HEAD
- 2026-12-02 — author chose option A: 2.4.1 keeps the metric definitions; Ch.4 §4.1 renamed "Mô hình đề xuất" in the Doc's contents list and in T25's outline.
- 2026-12-02 — removed the generic intro paragraph under 2.4 (author: too general); 2.4 heading now leads straight into 2.4.1.
- 2026-12-02 — shortened 2.4.2 (3 → 2 paragraphs) and 2.4.5 (2 → 1 paragraph), generic sentences removed.
=======
>>>>>>> parent of 5567b65 (tasks: T25 outline 4.1 becomes the proposed model; T29 log)
- 2026-12-02 — mistake found: the Doc's approved MỤC LỤC already puts the proposed system in Ch.3 §3.4 and has 2.4 = "Hàm mất mát chống nhãn nhiễu", 2.1.4 = cắt bỏ/cắt đoạn. Reverted the 4.1 rename (Doc + T25). The body's new 2.4 "Đánh giá và chẩn đoán" does not match the outline; placement to be decided with the author.
- 2026-12-02 — author chose to keep the evaluation concepts as a new 2.5 (after the outline's 2.4 loss-for-noisy-labels). Metrics subsection removed from Ch.2 and saved to `T29-nhap-4.1-do-do.md` for §4.1; equations renumbered (2.1)–(2.2); reference to 2.4.3 → 2.5.2; 2.5 lines added to the Doc's MỤC LỤC and T25 outline. In the body the section still shows as 2.4 until T25 writes 2.4.
- 2026-12-02 — human-level performance removed from 2.5.1 (not measured; author: do not write what was not done). Heading now "Mốc so sánh: mô hình đối chứng và sai số Bayes" in body and MỤC LỤC.
- 2026-12-02 — wrote 2.1.4 (cắt bỏ vs cắt đoạn; code: `dl/encode.py` _encode_chunked / encode_tokens_chunked) and 2.4 (soft labels `extra.group_soft_targets`, SCE α 0.1 β 1 A −4, GCE q 0.7 from `train_dl.NoisyLabelLoss`, logit adjustment τ 1) in the Doc. Equations: (2.1)–(2.2) in 2.4, 2.5 renumbered (2.3)–(2.4). ✍️ marker: original papers of SCE/GCE/logit adjustment not in the reference list. Body numbering now matches MỤC LỤC; the four 2.5.x headings still need Tab.
- 2026-12-02 — indented the four 2.5.x headings via the author's Chrome (Tab in the Docs UI); API check: all four at list level 2 → 2.5.1–2.5.4. Ch.2 body now matches MỤC LỤC. Waiting for the author's review of Ch.2.
- 2026-12-02 — Ch.3 pass 1 of 3 (title, 3.1, 3.2) written in the Doc (backup `1_SCRjmX9golcov7oix_D--bsirEaS18y1XaRR_LPhuk`).
  All numbers on v3 from `scripts/t29_ch3_v3.py` → `artifacts/eda/ch3-v3.json` (groups 23,578; repost rows 11,990 = 39.6 %;
  salary IQR fence 28, 1,948 above, 13 > 200, 115 < 2; split shift χ² 414.44, PSI 0.0739 / 0.0645; rows/group 1.43 / 1.00 / 1.02)
  plus T23 (5,220 conflicts, 30,279) and T24 (3,665 groups, 8,316 rows, oracle 0.8133 / 0.9742). New: 3.2.2 Lọc v3,
  3.2.4 Tiền xử lý tiếng Việt (Bảng 3.4), Bảng 3.6 class share per split; old split Bảng 3.3 removed (⛔ T21 on v3);
  Bảng 3.1 roles fixed for 11 columns; dev size of nhóm_nghề_khác 25 → 14; tables renumbered 3.3–3.9.
  Next: pass 2 (3.3 EDA on v3 = T27), pass 3 (3.4 Mô tả hệ thống). Waiting for review.
- 2026-12-03 — Ch.2 rewritten as a draft, `tasks/T29-nhap-chuong-2.md` (author's voice, no icons, v3 only), checked with
  the new skills `kiem-tra-van` and `kiem-tra-chinh-xac`; 7 findings fixed. Variance signals now have a file:
  `scripts/t29_variance_v3.py` → `artifacts/eda/variance-v3.json` (seed sd 0.0023–0.0068 macro-F1 over 14 five-seed
  families; best−last dev macro-F1 drop median 0.0110, range 0.0003–0.0299 over 81 runs; final model 0.0264, best epoch 19/80).
  Not yet written to the Doc (gws re-login pending).
- 2026-12-03 — Ch.2 written into the Doc from `tasks/T29-nhap-chuong-2.md` (backup copy
  `10I26PnKtZN7IpdBnhSC_RHFJiMMStaeLsgdv8PLPAAg`). Headings, numbering and heading ids kept; body replaced
  section by section; equations (2.1)–(2.4) centred, italic, with sub/superscripts. 2.1.3 list turned into
  prose and the 2.5 intro paragraph dropped (author removed a generic intro before). Waiting for review.
- 2026-12-03 — Ch.1: 1.4 merged with its two sub-headings (which rendered as 1.5/1.6 in the body) into one 1.4:
  why BERT [19], then the two job/salary works [13], [14], then the gap. Bảng 1.1 and the world-research
  placeholder removed; MỤC LỤC lines 1.4.1/1.4.2 removed. Body numbering now matches MỤC LỤC (1.5 = thách thức).
  Backup `1-9QsobgwOtKqPF76yBpqh7Tv4DAhfQlXTRAWk7PGDfo`. Draft `tasks/T29-nhap-chuong-1-muc-1.4.md`.
- 2026-12-03 — author: drop SCE and GCE from the thesis (the final model uses CE only). Removed from 2.4 in the
  Doc and the draft; 2.4 keeps group soft labels and logit adjustment (both run in T24); logit equation now (2.2).
- 2026-12-03 — Ch.1 checked with `kiem-tra-van` / `kiem-tra-chinh-xac`; 10 fixes written to the Doc (backup
  `1rixEoop8EhAsgfaCd7NWyuuZRZw8VommsJX3_rG1wAQ`): unsourced title claim, target sentence split, PhoBERT cut
  aligned with Ch.3 (train+dev 67.3 % / 21.6 %), repeated numbers kept once, linear probe removed (none on v3),
  noise-handling wording, final-model dev/test numbers in 1.9, [19] contrast sentence removed, 1.10 Ch.2 summary.
  Open: abstract still quotes `dl-mtl-cafebert-rnn-sal17chunk-s42` (h=100, 0.6320 / 3.51), not the final h256 model.
- 2026-12-03 — Abstract (TÓM TẮT) fixed in the Doc: two stages as in 1.8, comparison bars without the linear probe,
  results from the final model `dl-mtl-cafebert-rnn-sal17chunk-h256-s42` (dev 0.6425 / 3.48 tr, 37.7 % below the
  5.586 tr median floor of `floors-sal17-11c.json`; test 0.6262 / 3.85 tr); placeholder line removed.
  VietJobs-37K left out pending the author (crosswalk still marked draft in its 04-results row).
- 2026-12-03 — author: VietJobs-37K goes into the abstract — macro-F1 0.6291 (strict, 2,814 rows), MAE 5.99 tr
  (6,114 rows), from `artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/external_37k/metrics.json`.
- 2026-12-03 — author: the VietJobs-37K sentence also goes into 1.9 (Đóng góp).
- 2026-12-03 — author (pasted plan + answers): SCE and GCE back in 2.4; 2.4 rewritten (random vs inconsistent
  labels and the ceiling; soft labels q_k = n_{g,k}/n_g with weighted CE (2.2)–(2.3); SCE (2.4); GCE (2.5); logit
  adjustment (2.6) with the double-correction note; acceptance rule). 3.2.2 extended: no-relabel rule, new Bảng 3.4
  (five conflict pairs, `scripts/t24_pairs.py`), results of the four methods, why none was kept, three limitations.
  Tables 3.4–3.9 renumbered 3.5–3.10. Backup `1iYu-zwWdqzt1--UehX2cphnB2Xj48pv5jMsTWJqt2l8`.
  The DANH MỤC BẢNG is a Docs table-of-contents element: the author refreshes it in the Docs UI.
- 2026-12-03 — author: split part B. 3.2.2 keeps the data side (no-relabel rule, Bảng 3.4 with train conflict
  counts only) and points to 4.6; new "Chương 4" heading and 4.6 (typed numbering, not in the Docs list) hold
  model errors per pair, the four results, why none was kept, limitations. 2.4 points to 4.6.
  Incident: one write landed 16 characters off (the Doc changed between read and write); it broke the 3.2.3
  heading, the 2.5 heading, the Table 3.4 caption and "Phụ lục B". All repaired the same session; later writes
  use `writeControl.requiredRevisionId`. Backup before the split: `1tu2Zy5GhTg5zo0PC7oSAvu89p3RN2Bs2xZkM3WTikGg`.
- 2026-12-04 — Ch.3 draft `tasks/T29-nhap-chuong-3.md` (3.1–3.4, new 3.4 system description), not yet in the Doc.
  Author decisions: add 3.4 per T25; 3.3 measured on v3 (30,279); 3.3.4 per encoder; 3.2.2 says four methods;
  count by rows, the 34,899 groups of the raw file dropped. Measured read-only: token lengths of five encoders
  on v3 train/dev → `artifacts/eda/token_lengths-sal17-11c-5enc.json`; `scripts/t24_pairs.py` re-run →
  `artifacts/eda/t24-pairs.json`; multi-label groups in train (3,665 groups, 8,316 rows) →
  `artifacts/eda/t24-conflict-groups.json`. Checked with kiem-tra-van, kiem-tra-chinh-xac, soi-lap-luan.
  Open for the author: architecture figure for 3.4.1 (none matches h256/c64), Gini/Zipf, salary mean/max/percentiles
  and EDA figures on v3 (T27). Waiting for review before writing to the Doc.
- 2026-12-04 — salary-mask check on v3 (author asked): tests pass, but `vitext.mask_salary` misses pay written
  without a unit ("8.000.000 - 10.000.000") and with `m`/`k` ("8-12m", "500k"). The posting's own salary figure is
  still visible in 188 of 30,279 rows (train 127, dev 25, test 36) → `artifacts/eda/mask-leak-v3.json`. Final model
  dev MAE 3.4804 with those rows, 3.4878 without (25 leaked rows: 2.775) → `artifacts/eda/mask-leak-impact-dev.json`.
  Draft 3.2.3 sentence "0 tin còn con số kèm đồng hoặc USD" is true but incomplete. Author to decide: state the
  limitation, or fix the mask (re-encode and retrain every v3 run).
- 2026-12-04 — same check on ext37k (6,161 rows of `ext37k-sal.csv`): its input uses `external.mask_salary_strict`,
  own salary figure visible in 1 row → `artifacts/eda/mask-leak-ext37k.json`. Every ext37k row carries `<SALARY>`
  (silver salary is read from the text) vs 3,940 of 30,279 v3 rows. ext37k text has only 3 columns (no 8 extra
  fields), already measured in T30 (dev MAE 3.480 → 5.046 without them).
- 2026-12-04 — Ch.3 written into the Doc from `T29-nhap-chuong-3.md` (author approved). Backup copy
  `1dIjwyLY-sQhB_1n8UmgnrnbP3s6ptRicNyYS6Si4mR8`. Index-based `batchUpdate`, one step per fresh read with
  `requiredRevisionId`, dry-run first on a scratch copy (same 97 paragraphs/tables). Removed: old Bảng 3.2
  (group tiers), Bảng 3.9 (47.707-scope salary shape), Hình 3.1/3.2/3.4 (old scope). 3.4 headings use literal
  numbers ("3.4.", "3.4.1."…) because the API cannot add items to `kix.list.44` after 3.3.4. Not written:
  the `⛔`/`✍️` lines (T27 numbers, Hình 3.5 architecture, [14] hyper-parameters). Hình 3.1 (eda-06) caption
  is in place but the image paragraph is empty: author inserts the PNG. Author refreshes the figure/table lists.
- 2026-12-04 — Near-duplicate limitation (T21 on v3) added to 3.2.5 in `T29-nhap-chuong-3.md` and in the Doc,
  after the "Phép chia chạy hai tầng" paragraph. Backup copy `1w_fjU8PVVfFrb6fYo6Mpa6AUnsbDPGc0dAfkJrdJr3o`.
- 2026-12-04 — Author: the near-duplicate paragraph is not needed. Removed from 3.2.5 in the Doc and the draft;
  the T21 v3 measurement stays in `tasks/T21-trung-gan-test-train.md` only.
- 2026-12-04 — Bảng 3.1 shortened (author's request) in the draft and the Doc: 4 rows Văn bản / Trường phụ /
  Không dùng / Nhãn. Backup copy `1jfK6IIsD79igHz3q1h3Kw-6opGjX3fxaRmbeaUN6eyk`. The 14 /kiem-tra-van findings
  on the Doc's Ch.3 are with the author, not applied.
- 2026-12-04 — Bảng 3.1 and the paragraph after it rewritten (author approved): input counts (3 + 8 = 11 columns)
  in the table, label column is `salary_mid` (the model predicts the midpoint only), paragraph keeps only the
  "11 columns" sentence and fill rates. Draft and Doc. Backup copy `1QNXbBGEW9zr1XJrJixHzlpdBF5bBe8S2IoFF5lxAQ0Y`.
- 2026-12-10 — author: the bias–variance measurements go in a new Ch.4 heading 4.8.3 "Độ lệch và phương sai"
  (definitions stay in 2.4.2 of the Doc). Added to T25's outline; not yet in the Doc's MỤC LỤC or body (gws login
  expired). Open: measure train macro-F1 for the bias gap or state it as a limitation; use the label ceiling 0.8133
  as a bar or not; T25 says 2.4 = nhãn nhiễu / 2.5 = đánh giá while the Doc's MỤC LỤC says 2.4 = đánh giá.
  Note: `variance-v3.json` lists `cafebert-dense` and `t24base` separately but they are the same runs → 13 Dense
  classification families, not 14.
- 2026-12-10 — 4.8.3 heading written to the Doc: MỤC LỤC line after 4.8.2 and HEADING_3 in the body before 4.9
  (same indents as 4.8.2). Body text not written yet. Backup copy `17RqSPVeL7U49KchHFs1lCvhly_xrd3yHJxMZc0sG3kQ`.
- 2026-12-10 — `artifacts/eda/variance-v3.json` was missing from disk; re-ran `scripts/t29_variance_v3.py` (`.venv`).
  Every number in `T29-nhap-4.8.3.md` matches the new file: seed sd 0.0023–0.0068 (13 `f1_macro` families),
  0.0235–0.0353 (5 `mae_trieu`), best→last drop median 0.0093 Dense (65) / 0.0157 RNN (15), 80 runs; final model
  epoch 19/78/80 = 0.6425 / MAE 3.480 / 0.6161 from `history.jsonl`. Tie threshold 0.008 is in Doc §4.1, as the draft says. Draft still
  waits for the author's approval before it goes into the Doc.
- 2026-12-10 — author approved; 4.8.3 body (5 paragraphs, verbatim from `T29-nhap-4.8.3.md`) written to the Doc under
  the 4.8.3 heading with `requiredRevisionId`, NORMAL_TEXT justified like 4.8.2. Re-read: all 5 paragraphs match the
  draft, 4.9 heading untouched. Same text plus the source block added to `05-chuong-4-thuc-nghiem.md`. Doc and repo
  4.8.3 compared at this revision: identical.
