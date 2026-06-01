# Public Result Summaries

This directory contains compact summary artifacts only. Raw datasets, packet
captures, generated feature matrices, per-window scores, and full experiment
folders are intentionally not redistributed.

## Contents

- `lfses_mahalanobis/`: summary tables for the LFSES Mahalanobis analysis,
  including descriptor ablation, baseline comparison, computational cost,
  family energy, and whitened contribution summaries.
- `xiiotid/`: strict X-IIoTID external-validation summaries, including
  threshold sensitivity, class2 threshold recovery, seed robustness, and
  strict-vs-host-activity comparisons.
- `paper_tables/`: IEEE-style table exports generated from the analysis
  summaries.

## Reproduction Boundary

To reproduce these summaries, obtain the original datasets from their official
release channels or authors and run the preprocessing/evaluation scripts in
`src/preprocessing` and `src/experiments`.
