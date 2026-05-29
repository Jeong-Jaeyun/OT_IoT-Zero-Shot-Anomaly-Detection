# Spectral QBM OT

Laplacian-Fourier spectral energy pipeline for zero-shot OT/IoT anomaly detection.

## Quick Start

```bash
pip install -r requirements.txt
python src/main.py --config configs/default.yaml --config path/to/data.yaml
```

## Current Focus

- Generic flow CSV ingestion and scenario-aware windowing
- Canonical 5-tuple flow deduplication over a fixed global node space
- Spatial GFT, temporal FFT, and cross-spectral LF descriptors
- Normal-only Ledoit-Wolf Mahalanobis energy with chi-squared and empirical thresholds

The Laplacian self-loop value is a numerical stability regularizer for inactive
or isolated nodes, not a replacement for disconnected-component handling.

RBM free energy remains available as a secondary backend:

```bash
python src/main.py --config configs/default.yaml --config path/to/data.yaml --config configs/model_qbm.yaml
```

Qiskit statevector circuit simulation is available as the quantum QBM backend:

```bash
python src/main.py --config configs/default.yaml --config path/to/data.yaml --config configs/model_qiskit_qbm.yaml
```

Descriptor group ablations can be run with:

```bash
python src/experiments/ablation.py --config configs/default.yaml --config path/to/data.yaml --force-descriptors
```

Each ablation writes to its own `outputs/ablation/<name>` and
`artifacts/ablation/<name>` directory so reports, descriptors, and case files
remain traceable.

The default descriptor mode is `compact`: `[R_G, H_G, E_low, E_high]`,
temporal core, and cross terms. Use `fusion.descriptor_mode: full` for the
legacy 47-dimensional descriptor with selected spectral modes.

Use `spectral.mode: exact` for main results. `chebyshev` is only a scalability
appendix mode because it approximates spectral energy without an exact
eigenbasis/GFT.

The data config must provide `data.raw_csv` or `data.raw_root` plus the canonical flow columns:
`timestamp`, `duration`, `protocol`, `src_ip`, `src_port`, `dst_ip`, `dst_port`, `state`, `packets`, `bytes`, and `label`.

## Main Outputs

- `outputs/.../reports/metrics.json`
- `outputs/.../reports/scores.csv`
- `outputs/.../reports/descriptor_direction_summary.csv`
- `outputs/.../reports/descriptor_correlation_matrix.csv`
- `outputs/.../descriptors/descriptor_metadata.csv`
- `artifacts/.../windows/window_stats.csv`
