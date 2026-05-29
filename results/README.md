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

Regeneration helper scripts are local-only and intentionally excluded from the
uploaded repository. The checked-in files here are the curated paper-facing
outputs copied from `data\processed\experiments`.

## Low-Data Sensitivity

`lfses_low_data_sensitivity` contains supplementary train-size sensitivity
outputs:

- `summary.csv`: per-policy, per-fraction, per-seed scalar metrics.
- `summary_by_fraction.csv`: mean/std aggregate metrics by train fraction.
- `family_recall.csv`: family-wise recall for each run.
- `family_recall_mean.csv`: mean/std family-wise recall across seeds.
- `variant_recall.csv`: variant-wise recall by train fraction.
- `semantic_phase_topic_feature_diff.csv`: phase/topic feature comparison.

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
