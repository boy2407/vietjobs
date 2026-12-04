# Final model: CafeBERT multi-task RNN, hidden 256, on data v3

The thesis reports one model, `dl-mtl-cafebert-rnn-sal17chunk-h256-s42`, trained on data v3
(`splits-sal17-11c`), and reports a `test` score for no other run. It was the best run on dev
for both tasks: macro-F1 0.6425 and salary MAE 3.480 (`artifacts/<run_id>/metrics.json`). A
gap below 0.008 dev macro-F1 counts as a tie, and a tie goes to the simpler option. That is why
one multi-task run was chosen over the two single-task runs, which tie with it (category RNN
0.6406; salary RNN MAE 3.540) (author, 2026-12-04).

## Considered options

- **The hidden-100 run `dl-mtl-cafebert-rnn-sal17chunk-s42`**: chosen on dev on 2026-12-02,
  before `test` was opened. It is 0.0105 macro-F1 behind on dev. The hidden-256 run was
  trained afterwards as a diagnostic (T30), and its `test` score was opened after the hidden-100
  score. The switch rests on dev alone, but the hidden-256 `test` number is test-informed and the
  thesis says so.
- **BamiBERT hidden 256**: ties on dev (0.6420; MAE 3.480 vs 3.510), and holds up better on
  ext37k and on postings without the extra fields. It was not chosen because ext37k is not a
  selection criterion. The thesis names it as the equivalent alternative.

## Consequences

- The `disclosed` task leaves the thesis: every v3 row is salary-disclosed.
- Only one seed exists for this run. Its seed variance is a stated limitation, not measured.
- If a posting lacks the extra fields (location, experience, benefits, …), dev salary MAE rises
  to 5.046 (T30). This is reported in §6.3.
- The linear probe on v3, which Rule 12 needs as a bar, is still to run (T34).
