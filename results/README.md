# Results

Only compact public summaries are tracked in this repository.

The full experiment folders, generated feature matrices, per-window scores,
manifests, packet captures, and raw datasets are local artifacts and are
ignored by Git.

See `summary/` for the public tables:

- `summary/lfses_mahalanobis/`: LFSES Mahalanobis descriptor ablation,
  external baseline, computational cost, family energy, and contribution
  summaries.
- `summary/xiiotid/`: strict X-IIoTID threshold sensitivity, class2 recovery,
  seed robustness, and strict-vs-host-activity summaries.
- `summary/paper_tables/`: IEEE-style table exports.

To reproduce the summaries, obtain the original datasets from the official
release channels or authors and run the scripts under `src/preprocessing` and
`src/experiments`.
