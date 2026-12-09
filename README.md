# VERA-ECG

Code, evaluation protocols, and manuscript files for:

**VERA-ECG: Verifiable Evidential Fusion and Anatomy-Grounded Interpretation for Reliable 12-Lead Electrocardiography**

Yihao Wen, Jun Zeng

## Overview

VERA-ECG is a verifiable multimodal framework for 12-lead electrocardiography. It combines:

- a 36-dimensional millivolt FiLM descriptor with dual-stream 1D/2D encoding;
- Prior-Discounted Cumulative Beta-Evidential Fusion (PC-BEF) for multi-label calibration;
- an uncertainty-coupled Anatomy-Grouped Presence-Gated Evidence Bottleneck (APEB);
- a full-pipeline 4 x 4 coronary-territory counterfactual audit.

Headline results on the patient-isolated PTB-XL test set (n = 2,158, three seeds):

| Item | Result |
|---|---|
| APEB diagnostic macro-AUROC | **0.9288 ± 0.0008** |
| APEB macro-AP / macro-F1 | 0.8246 / 0.7421 |
| Diagnostic-evidence contradiction | **0.40% ± 0.22%** |
| PC-BEF clean ECE | **0.0159 ± 0.0011** |
| Corruption-range AUROC | 0.9185-0.9257 |
| Full-pipeline counterfactual CSR | **5.79** (95% CI 4.83-7.15) |
| CPSC2018 five-fold macro-AUROC | **0.9104 ± 0.0041** |

The submitted CMPB manuscript is a 25-page, double-spaced manuscript with a separate title page. The final summary artifacts are in `results/final/`.

## Repository layout

```text
paper/                 CMPB submission files, compiled manuscript, title page, cover letter, highlights, figures
scripts/              Training, evaluation, calibration, counterfactual, statistical, and plotting scripts
models/               Model definitions (InceptionTime, ResNet-1D, Beta-evidential fusion, APEB)
results/final/        Authoritative final summary (MASTER_RESULTS.md, master_tables.csv, counterfactual JSON, key numbers)
results/              Per-experiment JSON/NPZ artifacts, including legacy Stage-1 to Stage-5 runs
splits/               PTB-XL split mapping and CPSC2018 fold definitions
figures/              Final standalone Figure_1.pdf to Figure_6.pdf
```

`paper/Manuscript.pdf` is the compiled manuscript. `paper/Manuscript.tex` builds against `paper/references.bib`; `paper/Manuscript.bbl` is included for a self-contained build.

## Data

- **PTB-XL**: https://physionet.org/content/ptb-xl/1.0.3/
- **CPSC2018**: public challenge data
- **ECG-QA**: https://github.com/JingerLove/ecg-qa (legacy Stage-5 experiments only; not part of the CMPB paper)

Raw datasets, rendered images, model checkpoints, and LoRA adapters are not redistributed here. They are public or regenerable using the commands below.

Expected local layout:

```text
data/
  processed/ptbxl_100/
  processed/ptbxl_100_mv/
  rendered/ptbxl_320/
  phase0_features/
  vera_features/
  vera_apeb/
  evidence/
  cpsc2018_100/
  cpsc2018_fold1_100/ ... cpsc2018_fold4_100/
features/
runs_vera/
```

## Environment

Python 3.10+ with PyTorch, torchvision, NumPy, SciPy, scikit-learn, pandas, Matplotlib, NeuroKit2, and wfdb. The repository's pinned environment is in `requirements.txt`.

```bash
pip install -r requirements.txt
```

## Reproduction entry points

```bash
# Stage 1: 1D signal encoder
python scripts/train_signal_mv.py --help

# Stage 1: 2D image encoder
python scripts/train_image_pre.py --help

# Stage 2: PC-BEF / TMC-Beta fusion
python train_stage2.py --help

# Stage 3: APEB
python train_apeb_revision.py --help

# Evaluation and statistics
python scripts/eval_stage2_6cond.py --help
python scripts/eval_apeb_corrupt.py --help
python scripts/run_counterfactual_4x4_fixed.py --help
python scripts/delong_tests.py --help
python scripts/delong_corrupt.py --help
python scripts/collect_master_results.py --help

# Final figures
python scripts/plot_final_submission_figures.py
```

Scripts use `ROOT = Path(__file__).resolve().parents[1]`; place the repository at the project root or adjust the path constants to your local data layout.

## Final results

`results/final/MASTER_RESULTS.md` is the authoritative summary used for the CMPB manuscript. `results/final/master_tables.csv` is the machine-readable long table. `results/final/counterfactual_4x4_fixed.json` contains the 4 x 4 counterfactual matrix and bootstrap intervals.

The legacy `results/VERA_*.json` files and the Stage-5 ECG-QA predictions are retained for provenance. The Stage-5 LLM/ECG-QA branch is **not** part of the CMPB paper; it is documented as a negative/marginal result and should not be mixed with the final paper numbers.

## Citation

If you use this code or results, please cite the manuscript in `paper/` and the repository metadata in `CITATION.cff`.

## License

See `LICENSE`.
