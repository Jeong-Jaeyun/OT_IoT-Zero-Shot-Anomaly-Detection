# OT/IoT Zero-Shot Anomaly Detection

This repository contains the public, detection-focused components for
Mahalanobis energy based zero-shot anomaly detection on OT/IoT communication
features.

The release scope is intentionally narrow:

- LFSES-style preprocessing and window feature construction.
- Mahalanobis and external-baseline evaluation scripts.
- Strict X-IIoTID tabular preprocessing and evaluation scripts.
- Paper-facing summary tables and compact result summaries.

Raw datasets, packet captures, generated feature matrices, per-window scores,
device-control scripts, and ransomware traffic-generation code are not
redistributed in this repository.

## Repository Layout

```text
src/
  preprocessing/        Dataset preparation and LFSES window preprocessing
  experiments/          Mahalanobis analysis and evaluation runners

results/
  summary/              Compact public summary CSV/LaTeX tables only

config/
  rashpi.mqtt.example   Local configuration template only
```

Non-public local folders such as `data/`, `video_record/`, `scripts/`,
`src/attack_simulator/`, `IoT_device/`, `external/`, and working notes under
`docs/` are ignored by Git.

## Data Availability

Raw datasets are not included. Please obtain public datasets from their
official release channels or authors. For X-IIoTID, place the raw CSV at:

```text
data/raw/archive/X-IIoTID dataset.csv
```

The preprocessing scripts assume user-supplied local data and write generated
artifacts under `data/processed`, which is ignored by Git.

## Strict X-IIoTID Benchmark

Prepare the leakage-resistant tabular benchmark:

```powershell
python .\src\preprocessing\prepare_xiiotid_strict.py `
  --input-csv ".\data\raw\archive\X-IIoTID dataset.csv" `
  --output-root ".\data\processed\xiiotid_strict" `
  --overwrite
```

Run q99 calibrated Mahalanobis and baseline evaluation:

```powershell
python .\src\experiments\run_xiiotid_strict_baselines.py `
  --prepared-root ".\data\processed\xiiotid_strict" `
  --output-root ".\results\xiiotid_strict_baselines_q99" `
  --threshold-quantile 0.99 `
  --max-baseline-fit-rows 50000 `
  --overwrite
```

Public summary outputs are curated under `results/summary/xiiotid`.

## LFSES Mahalanobis Analysis

The paper-facing LFSES Mahalanobis analysis runner is:

```powershell
python .\src\experiments\run_lfses_mahalanobis_main_analysis.py
```

IEEE-style tables can be regenerated from the analysis outputs:

```powershell
python .\src\experiments\prepare_ieee_paper_assets.py
```

Only compact summaries are tracked in `results/summary`.

## Safety Boundary

Ransomware traffic generation, device-control code, credentials, packet
captures, and video records are intentionally excluded due to dual-use and
privacy concerns. This repository provides detection, preprocessing, and
evaluation components only.
