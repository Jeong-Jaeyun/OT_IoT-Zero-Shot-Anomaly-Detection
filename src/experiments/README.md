# LFSES Experiment Code Map

This folder contains the experiment runners built on top of the processed
window tables.

## Main Scripts

- `run_lfses_window_smoke.py`
  - Single-policy smoke test.
  - Uses `network_only_endpoint` by default.
  - Trains on the first 70% of normal windows and validates on the remaining
    normal windows plus all attack windows.

- `run_lfses_full_experiment.py`
  - Runs the main policy and semantic ablations.
  - Produces `data\processed\experiments\lfses_full\summary.csv`.

- `run_lfses_diagnostics.py`
  - Runs overfitting diagnostics.
  - Includes threshold sweep, feature ablation, and consistency-preserving weak
    attack sensitivity.
  - Produces `data\processed\experiments\lfses_diagnostics\diagnostics_summary.csv`.

- `run_lfses_low_data_sensitivity.py`
  - Runs supplementary low-data sensitivity checks.
  - Sweeps normal training evidence over 5%, 10%, 25%, 50%, and 80% using
    contiguous normal blocks, while keeping attack runs validation-only.
  - Produces compact curated outputs under `results\lfses_low_data_sensitivity`.

## Recommended Order

```powershell
python .\src\preprocessing\pcap_to_lfses_flows.py
python .\src\preprocessing\build_lfses_windows.py --feature-set network_only --graph-mode endpoint
python .\src\preprocessing\build_lfses_windows.py --feature-set semantic_enhanced --graph-mode device_phase
python .\src\preprocessing\build_lfses_windows.py --feature-set semantic_enhanced --graph-mode device_topic

conda run -n QEC python .\src\experiments\run_lfses_full_experiment.py
conda run -n QEC python .\src\experiments\run_lfses_diagnostics.py
python .\src\experiments\run_lfses_low_data_sensitivity.py
```

## Interpretation

Use `network_only_endpoint` as the main result. Treat semantic graph modes and
diagnostics as ablation and robustness checks, not as final performance claims.
