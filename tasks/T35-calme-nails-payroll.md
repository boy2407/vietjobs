# T35 — Calme Nails monthly sheets with daily sales and payroll

## Goal

Create a separate worksheet for each month. Each worksheet takes daily sales per employee, then calculates that month's fixed pay, commission, and total salary. Keep employee-reference, comparison, bill-detail sheets and job-count columns out.

## Checklist

- [x] Locate and inspect the source workbook and its sheets, formulas, and existing monthly pay inputs.
- [x] Make separate monthly sheets with daily sales inputs and salary calculations.
- [x] Preserve the source workbook and save a separate refined copy.
- [x] Reopen and verify the saved workbook formulas and presentation.

## Done criteria

Each month's sheet has day rows and each employee's sales columns, then a monthly pay table. The dashboard summarizes the month sheets. There is no employee-reference sheet or job-count column. The original Downloads workbook remains unchanged.

## Progress log

- 2026-12-07 — Added one employee slot to all 13 month sheets. Pending the author's details, the name is `Nhân viên mới`; base pay and commission rate are blank editable cells C44:D44. The daily header reads the name at A44. New daily revenue is in D6:D36; store revenue moved to E, daily totals to F. Store payroll moved to row 45, new employee payroll is row 44. Report references now include the new revenue column. Missing new pay settings prevent a complete payroll total once that employee has revenue. Native LibreOffice recalculation verified preserved inputs/totals across all months and a temporary scenario: 1,000,000 revenue with 4,000,000 base and 10% commission produces 4,100,000 new employee pay and 17,500,005 total payroll. Scenario values were not saved in the delivered file. Updated the existing `Calme_Nails_Doanh_Thu_Ngay_Theo_Thang_Da_Sua.xlsx`.

- 2026-12-07 — Removed `Nhân viên` and all job-count columns from daily and salary tables at the author's request. Remapped revenue inputs and month totals into A:E and pay into A:F; updated report references. Verified in LibreOffice, then reopened the saved deliverable: 15 sheets, every daily revenue and monthly pay/rate input preserved in all 13 months, matching monthly totals, no removed labels/references or formula errors. December remains 53,000,045 revenue and 13,400,005 payroll. Updated `Calme_Nails_Doanh_Thu_Ngay_Theo_Thang_Da_Sua.xlsx` in place after checking the source had not changed during editing.

### Formula verification — 2026-12-07 repair

The author-entered December inputs were preserved. Native LibreOffice recalculation reproduced the failure: daily totals worked but monthly sales were 0 and payroll 9,500,000. The day column contained ISO strings rather than Excel date numbers, so the old `SUMIF(date,">0",sales)` excluded those rows. Converted all calendar and report dates to numeric Excel dates and replaced monthly aggregation with sums bounded to the actual days in each month. Saved automatic calculation settings.

The repaired file was recalculated in LibreOffice and reopened with a separate reader. December sales = 53,000,045; commissions = 800,000 and 3,100,005; salaries = 5,800,000 and 7,600,005; total payroll = 13,400,005; remaining = 39,600,040. The check compared every daily input and monthly pay/rate input against the author's source snapshot across all 13 month sheets. A temporary native-engine scenario verified January rate changes, a zero-revenue employee, February 28/29 exclusion, and monthly expense filtering. Scenario formula caches were removed before recalculation; otherwise the native converter reused an expense cache. The scenario data was never included in the delivered workbook.

### Presentation — 2026-12-07 repair

Applied muted plum headers, alternating light rows, blue editable numbers, clear employee column groups, consistent dates/currency, and emphasized month/pay totals. Rendered the populated December sheet and the multi-month report. Final file: `outputs/calme-nails-payroll-2026-12-07/Calme_Nails_Doanh_Thu_Ngay_Theo_Thang_Da_Sua.xlsx`. The author's original workbook remains intact.

- 2026-12-07 — Found `/Users/admin/Downloads/Calme_Nails_Chi_Tiet_Theo_Ngay.xlsx`. It has five sheets, a daily revenue entry grid, monthly salary summary, editable employee pay and commission, and a source-image reconciliation tab. The default employee commission rates are 10%. The bill-level source detail is not present yet.
- 2026-12-07 — Added `Chi tiết bill` with 1,000 entry rows, bill/date/technician allocation, service revenue, discount, commissionable revenue and work counts. The existing daily summary now rolls up bill allocations by selected month and technician. Changed day dates to follow the month/year selectors; existing pay inputs and five source tabs remain. Manual calculation check passed for a 1,000,000đ bill with 100,000đ discount: 900,000đ revenue, one work count, 90,000đ commission at 10%, and 5,090,000đ pay for Phương Anh. Changing the selected month excluded that December bill. Reopened the exported file and found no formula errors. Source workbook hash unchanged. Output: `outputs/calme-nails-payroll-2026-12-07/Calme_Nails_Chi_Tiet_Theo_Ngay_refined.xlsx`.
- 2026-12-07 — Author clarified that neither comparison nor bill-level detail is needed. Rebuilt the output from the original workbook, removed `Đối chiếu ảnh`, kept the daily input cells editable, and made the day dates follow the selected month/year. Removed the old image-comparison note. A temporary 1,000,000đ daily sale produced 100,000đ commission at the existing 10% rate and 5,100,000đ employee pay, then was cleared. Reopened the saved workbook: four sheets, no formula error cells or references to removed sheets.
- 2026-12-07 — Author clarified that revenue entry should be by month (December, January, etc.) and that each monthly row should calculate employee salary. Reworking the monthly grid and dashboard.
- 2026-12-07 — Final workbook `outputs/calme-nails-payroll-2026-12-07/Calme_Nails_Doanh_Thu_Luong_Theo_Thang.xlsx` has four sheets. `Nhập doanh thu` has one row per employee/month with year, month, jobs, sales, editable base pay and commission rate, calculated commission and total pay; 12/2026–12/2027 are prefilled. `Báo cáo` summarizes the selected month and the latest 12 months. Per-month pay inputs are stored on each row so future rate changes do not alter prior months. Verified December and January across the year boundary, zero revenue with full base pay, and the zero-pay store row; reopened and inspected the saved file. The source workbook remains unchanged.
- 2026-12-07 — Author clarified that each month should be its own sheet, with sales entered by day for each employee. Reworking the monthly sheets and summary.
- 2026-12-07 — Created `12-2026` and all 12 sheets of 2027. Each has 31 calendar positions, daily revenue and work-count inputs for the two technicians and the store, monthly totals, and a salary table with editable base pay and commission rate. Invalid dates are blank/gray and excluded from totals. `Báo cáo` links the 13 month sheets and monthly costs. In-memory checks for December and January reconciled revenue and salary to the report; saved workbook reopened with 16 sheets, 28 February dates, and no formula errors. Final output: `outputs/calme-nails-payroll-2026-12-07/Calme_Nails_Doanh_Thu_Ngay_Theo_Thang.xlsx`.
