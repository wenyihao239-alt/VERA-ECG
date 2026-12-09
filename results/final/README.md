# Final results (CMPB manuscript)

This directory is the authoritative summary for the CMPB manuscript.

- `MASTER_RESULTS.md` — final Stage-1 to Stage-5 summary. **Section 6 (Stage-5 ECG-QA) is not part of the CMPB paper** and is retained for provenance only.
- `master_tables.csv` — machine-readable long table used to build the manuscript tables.
- `counterfactual_4x4_fixed.json` — full-pipeline 4 x 4 counterfactual matrix, CSR, and bootstrap intervals.
- `KEY_NUMBERS.csv` — flat list of headline paper numbers with source pointers.
- `DELONG_REPORTED_RANGES.md` — per-class DeLong p-value ranges reported in the manuscript.

The legacy `results/VERA_*.json` files and `results/revision/` per-experiment artifacts are retained for reproducibility of the older Stage-1 to Stage-5 runs. Do not use the legacy Stage-5 numbers as CMPB paper results.
