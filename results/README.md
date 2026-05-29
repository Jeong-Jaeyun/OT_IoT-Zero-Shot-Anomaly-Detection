# Results

This folder contains curated result artifacts copied from
`data\processed\experiments`.

The raw captures, flow tables, and window graph tables remain under `data\`.
This folder is for paper-facing experiment outputs:

- `summary.csv`: policy-level metrics.
- `metrics.json`: full metrics for one policy.
- `family_summary.csv`: family-wise alarm/recall/energy summary.
- `variant_summary.csv`: intensity-wise summary.
- `seed_summary.csv`: seed-wise summary.
- `scores.csv`: per-window scores and predicted labels.
- `diagnostic_features.csv`: LFSES model input feature table.

Regenerate the curated result folder with:

```powershell
.\scripts\collect_results.ps1
```

Generate color-print IEEE-style PNG/PDF figures with:

```powershell
python .\scripts\generate_result_figures.py
```

Figure outputs are written to:

```text
results\figures
```

Current figure set:

- `policy_metrics`
- `roc_pr_curves`
- `score_distribution`
- `energy_spectrum`
- `energy_spectrum_by_policy`
- `descriptor_projection`
- `descriptor_projection_by_family`
- `family_recall_heatmap`
- `family_energy_bar`
- `variant_energy_boxplot`
