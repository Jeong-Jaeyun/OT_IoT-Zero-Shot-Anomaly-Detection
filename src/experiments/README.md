# Experiment Runners

This directory contains the public, detection-focused experiment runners.
Generated outputs are written under `results/` or `data/processed/` and are
ignored by Git except for curated summaries under `results/summary`.

## Public Runners

- `run_lfses_window_smoke.py`
  - Aggregates LFSES window node/edge tables and evaluates a Mahalanobis smoke
    test.

- `run_lfses_full_experiment.py`
  - Runs the original LFSES policy comparison on processed window tables.

- `run_lfses_diagnostics.py`
  - Runs diagnostic checks for thresholding, ablation, and weak-attack
    sensitivity.

- `run_lfses_mahalanobis_main_analysis.py`
  - Paper-facing Mahalanobis analysis: descriptor ablation, external baselines,
    threshold robustness, energy separation, whitened contribution summaries,
    and computational cost.

- `prepare_ieee_paper_assets.py`
  - Generates IEEE-style figures and tables from Mahalanobis analysis outputs.

- `run_xiiotid_strict_baselines.py`
  - Evaluates strict X-IIoTID tabular features with Mahalanobis, Isolation
    Forest, One-Class SVM, and LOF under a calibration-normal quantile
    threshold.

## X-IIoTID Strict Benchmark

```powershell
python .\src\preprocessing\prepare_xiiotid_strict.py `
  --input-csv ".\data\raw\archive\X-IIoTID dataset.csv" `
  --output-root ".\data\processed\xiiotid_strict" `
  --overwrite

python .\src\experiments\run_xiiotid_strict_baselines.py `
  --prepared-root ".\data\processed\xiiotid_strict" `
  --output-root ".\results\xiiotid_strict_baselines_q99" `
  --threshold-quantile 0.99 `
  --max-baseline-fit-rows 50000 `
  --overwrite
```

## LFSES Mahalanobis Analysis

```powershell
python .\src\experiments\run_lfses_mahalanobis_main_analysis.py
python .\src\experiments\prepare_ieee_paper_assets.py
```

Raw data and full generated result folders are intentionally not redistributed.
