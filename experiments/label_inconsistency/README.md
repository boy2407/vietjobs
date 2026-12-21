# Label inconsistency (IR) on train v3 — standalone experiment

A separate copy of the measurement. It reads `data/processed/splits-sal17-11c/train.csv`
(21,801 rows) and the CafeBERT SentencePiece model from the Hugging Face cache, and writes
only inside this folder. Dev and test are never read. Nothing in `src/`, `data/`,
`artifacts/` or `docs/bao-cao/` is changed.

| File | What it is |
|---|---|
| `analysis.py` | The measurement: five configurations × two text families, statistics, checks, figures |
| `test_analysis.py` | Hand-computed toy set; run it before trusting the real numbers |
| `analysis.ipynb` | The same steps, one cell each, with Vietnamese notes (not executed here: no Jupyter in either venv) |
| `results/ir_results.csv`, `results/checks.json` | Output of the run on 2026-12-21 |
| `figures/` | IR and duplicate coverage per configuration (family `M`) |
| `report/huong-dan-chinh-sua.md` | Findings, ready-to-paste thesis text for Ch1–Ch5, claim sweep, verified references |
| `report/dan-y/` | Revision outlines per chapter, in the `/dan-y` layout |
| `report/doc/doc.txt` | Google Doc text exported 2026-12-21 (modifiedTime 2026-12-21T03:08:07Z), the base of the outlines |

```bash
.venv/bin/python -m pytest -q experiments/label_inconsistency/test_analysis.py
PYTHONPATH=src .venv-dl/bin/python experiments/label_inconsistency/analysis.py
```

`.venv-dl` is needed for `sentencepiece` (Exp5). Its torch install is broken on this machine, so
Exp5 tokenizes with the SentencePiece model directly instead of the Hugging Face fast tokenizer;
both apply the same SentencePiece model, so equality of token sequences is the same test.

## Families

- `A_seg_unmasked`: `job_title_seg`, `description_seg`, `requirements_seg` — the key of
  `scripts/t24_ceiling.py`. Exp3 reproduces 0.8079. Exp4 appends the eight `*_masked` extra
  fields (their only copy), so its preprocessing is mixed.
- `M_model_input`: the chosen model's preprocessing (masked, not segmented). Exp4 is the
  model's input string; Exp5 its token sequence. Exp4 reproduces the 507 conflict groups /
  1,034 rows quoted in thesis §4.8.2.

## Why IR cannot rise when a field is added

Adding a field splits each old group g into subgroups h. For every class c,
n_{g,c} = Σ_h n_{h,c}, so max_c n_{g,c} ≤ Σ_h max_c n_{h,c}. Summing over g, the ceiling
Σ max / N cannot fall and IR cannot rise. This needs the same rows and a key that only
refines the previous one; Exp5 is not nested in Exp4 (tokenization can merge strings).
