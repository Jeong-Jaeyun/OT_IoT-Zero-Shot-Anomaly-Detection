#!/usr/bin/env python3
"""Prepare IEEE-style figures and tables for Paper 1."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ANALYSIS_DIR = ROOT / "results" / "lfses_mahalanobis_main_analysis"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "paper_ieee"


POLICY_LABELS = {
    "network_only_endpoint": "Network",
    "semantic_enhanced_device_phase": "Phase",
    "semantic_enhanced_device_topic": "Topic",
}

DESCRIPTOR_ORDER = [
    "Full LFSES",
    "edge-only",
    "w/o payload energy",
    "w/o topic diversity",
    "topology only",
    "node/window aggregate only",
]

FEATURE_SPACE_LABELS = {
    "full_lfses": "Full LFSES",
    "node_window_aggregate_only": "Node/window aggregate",
}


def numeric(frame: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    for column in columns:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def latex_escape(value: object) -> str:
    text = str(value)
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
    )


def metric(value: float | int | None, digits: int = 3) -> str:
    if value is None or pd.isna(value):
        return "--"
    return f"{float(value):.{digits}f}"


def percent(value: float | int | None, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return "--"
    return f"{100.0 * float(value):.{digits}f}"


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def figure_system_overview(output_dir: Path) -> None:
    labels = [
        ("MQTT/OT-IoT\nstream", "#4C78A8"),
        ("Window graph\nconstruction", "#72B7B2"),
        ("Laplacian\nspectrum +\nFourier time", "#F58518"),
        ("Edge/payload\nenergy\ndescriptor", "#B279A2"),
        ("Mahalanobis\nenergy", "#54A24B"),
        ("Alert / block", "#E45756"),
    ]
    fig, axis = plt.subplots(figsize=(7.2, 2.35))
    axis.set_xlim(0, 12)
    axis.set_ylim(0, 2.2)
    axis.axis("off")
    x_positions = np.linspace(0.25, 9.95, len(labels))
    width = 1.65
    height = 1.05
    for idx, ((label, color), x) in enumerate(zip(labels, x_positions)):
        box = patches.FancyBboxPatch(
            (x, 0.6),
            width,
            height,
            boxstyle="round,pad=0.04,rounding_size=0.06",
            facecolor=color,
            edgecolor="#222222",
            linewidth=0.8,
            alpha=0.92,
        )
        axis.add_patch(box)
        axis.text(x + width / 2, 1.125, label, ha="center", va="center", fontsize=7.7, color="white")
        if idx < len(labels) - 1:
            axis.annotate(
                "",
                xy=(x_positions[idx + 1] - 0.08, 1.125),
                xytext=(x + width + 0.08, 1.125),
                arrowprops={"arrowstyle": "->", "linewidth": 1.1, "color": "#333333"},
            )
    axis.text(
        6.1,
        0.16,
        "Conservative q99 thresholding over normal training energy",
        ha="center",
        va="center",
        fontsize=8,
        color="#333333",
    )
    fig.tight_layout(pad=0.2)
    save_figure(fig, output_dir, "fig1_system_overview")


def figure_energy_separation(analysis_dir: Path, output_dir: Path) -> None:
    scores = pd.read_csv(analysis_dir / "mahalanobis_full_lfses_scores.csv")
    numeric(scores, ["label", "energy", "decision_threshold"])
    validation = scores.loc[scores["experiment_split"].eq("validation")].copy()
    threshold = float(validation["decision_threshold"].median())
    log_threshold = np.log10(threshold + 1e-9)

    normal = validation.loc[validation["label"].astype(int).eq(0), "energy"].to_numpy(dtype=float)
    attack = validation.loc[validation["label"].astype(int).eq(1), "energy"].to_numpy(dtype=float)
    normal_log = np.log10(np.clip(normal, 0.0, None) + 1e-9)
    attack_log = np.log10(np.clip(attack, 0.0, None) + 1e-9)

    attack_frame = validation.loc[validation["label"].astype(int).eq(1)].copy()
    family_order = (
        attack_frame.groupby("profile")["energy"]
        .median()
        .sort_values()
        .index.astype(str)
        .tolist()
    )
    family_data = [
        np.log10(np.clip(attack_frame.loc[attack_frame["profile"].astype(str).eq(family), "energy"].to_numpy(dtype=float), 0.0, None) + 1e-9)
        for family in family_order
    ]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5), gridspec_kw={"width_ratios": [0.85, 1.45]})
    box = axes[0].boxplot(
        [normal_log, attack_log],
        labels=["Normal", "Attack"],
        showfliers=False,
        patch_artist=True,
        medianprops={"color": "#111111", "linewidth": 1.2},
    )
    for patch, color in zip(box["boxes"], ["#72B7B2", "#E45756"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    axes[0].axhline(log_threshold, linestyle="--", color="#333333", linewidth=1.0, label="q99 threshold")
    axes[0].set_ylabel("log10 Mahalanobis energy")
    axes[0].set_title("(a) Overall")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=7, loc="upper left")

    axes[1].boxplot(
        family_data,
        vert=False,
        labels=[family.replace("_", " ") for family in family_order],
        showfliers=False,
        patch_artist=True,
        medianprops={"color": "#111111", "linewidth": 1.1},
        boxprops={"facecolor": "#E45756", "alpha": 0.68},
    )
    axes[1].axvline(log_threshold, linestyle="--", color="#333333", linewidth=1.0)
    axes[1].set_xlabel("log10 Mahalanobis energy")
    axes[1].set_title("(b) Attack families")
    axes[1].grid(axis="x", alpha=0.25)
    fig.suptitle("Mahalanobis Energy Separation", fontsize=10)
    fig.tight_layout()
    save_figure(fig, output_dir, "fig2_energy_separation")


def figure_descriptor_ablation(analysis_dir: Path, output_dir: Path) -> None:
    frame = pd.read_csv(analysis_dir / "descriptor_ablation_summary.csv")
    numeric(frame, ["f1_mean", "f1_std", "fpr_mean", "fpr_std"])
    frame["order"] = frame["descriptor_label"].map({label: idx for idx, label in enumerate(DESCRIPTOR_ORDER)})
    frame = frame.sort_values("order")
    labels = frame["descriptor_label"].tolist()
    x = np.arange(len(labels))

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.15), sharex=True)
    axes[0].bar(x, frame["f1_mean"], yerr=frame["f1_std"].fillna(0.0), capsize=2.5, color="#4C78A8", alpha=0.85)
    axes[0].set_ylabel("F1")
    axes[0].set_ylim(0.0, 1.02)
    axes[0].set_title("(a) Detection F1")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x, 100.0 * frame["fpr_mean"], yerr=100.0 * frame["fpr_std"].fillna(0.0), capsize=2.5, color="#F58518", alpha=0.85)
    axes[1].set_ylabel("Validation FPR (%)")
    axes[1].set_title("(b) Operating point")
    axes[1].grid(axis="y", alpha=0.25)

    for axis in axes:
        axis.set_xticks(x)
        axis.set_xticklabels(labels, rotation=28, ha="right", fontsize=7.5)
    fig.suptitle("LFSES Descriptor Ablation", fontsize=10)
    fig.tight_layout()
    save_figure(fig, output_dir, "fig3_descriptor_ablation")


def figure_contribution(analysis_dir: Path, output_dir: Path, top_k: int = 8) -> None:
    contrib = pd.read_csv(analysis_dir / "whitened_contribution_summary.csv")
    numeric(contrib, ["attack_minus_normal", "attack_over_normal"])
    summary = (
        contrib.groupby("feature", dropna=False)
        .agg(attack_minus_normal=("attack_minus_normal", "mean"))
        .reset_index()
        .sort_values("attack_minus_normal", ascending=False)
        .head(top_k)
    )
    fig, axis = plt.subplots(figsize=(7.2, 3.25))
    axis.barh(summary["feature"][::-1], summary["attack_minus_normal"][::-1], color="#B279A2", alpha=0.86)
    axis.set_xlabel("Attack - normal contribution")
    axis.set_title("Top Covariance-Whitened Feature Contributions")
    axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    save_figure(fig, output_dir, "fig4_whitened_contribution")


def table_main_detection(analysis_dir: Path, table_dir: Path) -> None:
    base = pd.read_csv(analysis_dir / "baseline_comparison.csv")
    numeric(base, ["f1", "fpr", "recall", "precision", "auroc", "auprc"])
    frame = base.loc[base["method"].eq("mahalanobis")].copy()
    rows = []
    for _, row in frame.sort_values("policy").iterrows():
        rows.append(
            [
                POLICY_LABELS.get(row["policy"], row["policy"]),
                metric(row["f1"]),
                percent(row["fpr"]),
                metric(row["recall"]),
                metric(row["precision"]),
                metric(row["auroc"]),
                metric(row["auprc"]),
            ]
        )
    mean = frame[["f1", "fpr", "recall", "precision", "auroc", "auprc"]].mean()
    rows.append(["Mean", metric(mean["f1"]), percent(mean["fpr"]), metric(mean["recall"]), metric(mean["precision"]), metric(mean["auroc"]), metric(mean["auprc"])])
    tex = [
        "\\begin{table}[t]",
        "\\caption{Main Detection Performance of LFSES--Mahalanobis}",
        "\\label{tab:main_detection}",
        "\\centering",
        "\\footnotesize",
        "\\begin{tabular}{lcccccc}",
        "\\hline",
        "Policy & F1 & FPR (\\%) & Recall & Precision & AUROC & AUPRC \\\\",
        "\\hline",
    ]
    tex.extend(" & ".join(latex_escape(item) for item in row) + " \\\\" for row in rows)
    tex.extend(["\\hline", "\\end{tabular}", "\\end{table}"])
    write_text(table_dir / "table1_main_detection.tex", "\n".join(tex))


def table_baselines(analysis_dir: Path, table_dir: Path) -> None:
    frame = pd.read_csv(analysis_dir / "baseline_comparison_summary.csv")
    numeric(frame, ["f1_mean", "fpr_mean", "recall_mean", "precision_mean", "auroc_mean", "auprc_mean"])
    frame = frame.sort_values("f1_mean", ascending=False)
    tex = [
        "\\begin{table*}[t]",
        "\\caption{External Baseline Comparison under the Same q99 Calibration Protocol}",
        "\\label{tab:baseline_comparison}",
        "\\centering",
        "\\footnotesize",
        "\\begin{tabular}{llcccccc}",
        "\\hline",
        "Method & Feature space & F1 & FPR (\\%) & Recall & Precision & AUROC & AUPRC \\\\",
        "\\hline",
    ]
    for _, row in frame.iterrows():
        tex.append(
            " & ".join(
                [
                    latex_escape(row["method_label"]),
                    latex_escape(FEATURE_SPACE_LABELS.get(row["feature_space"], row["feature_space"].replace("_", " "))),
                    metric(row["f1_mean"]),
                    percent(row["fpr_mean"]),
                    metric(row["recall_mean"]),
                    metric(row["precision_mean"]),
                    metric(row["auroc_mean"]),
                    metric(row["auprc_mean"]),
                ]
            )
            + " \\\\"
        )
    tex.extend(["\\hline", "\\end{tabular}", "\\end{table*}"])
    write_text(table_dir / "table2_external_baselines.tex", "\n".join(tex))


def table_cost(analysis_dir: Path, table_dir: Path) -> None:
    frame = pd.read_csv(analysis_dir / "computational_cost_summary.csv")
    numeric(frame, ["fit_time_seconds_mean", "score_time_seconds_mean", "score_time_per_window_ms_mean"])
    frame = frame.sort_values("fit_time_seconds_mean")
    tex = [
        "\\begin{table}[t]",
        "\\caption{Energy-Head Computational Cost}",
        "\\label{tab:computational_cost}",
        "\\centering",
        "\\footnotesize",
        "\\begin{tabular}{lccc}",
        "\\hline",
        "Method & Fit (ms) & Score/window ($\\mu$s) & Score total (ms) \\\\",
        "\\hline",
    ]
    for _, row in frame.iterrows():
        tex.append(
            " & ".join(
                [
                    latex_escape(row["method_label"]),
                    metric(1000.0 * row["fit_time_seconds_mean"], 2),
                    metric(1000.0 * row["score_time_per_window_ms_mean"], 2),
                    metric(1000.0 * row["score_time_seconds_mean"], 2),
                ]
            )
            + " \\\\"
        )
    tex.extend(["\\hline", "\\end{tabular}", "\\end{table}"])
    write_text(table_dir / "table3_computational_cost.tex", "\n".join(tex))


def write_csv_summaries(analysis_dir: Path, table_dir: Path) -> None:
    pd.read_csv(analysis_dir / "baseline_comparison.csv").loc[
        lambda df: df["method"].eq("mahalanobis")
    ].to_csv(table_dir / "table1_main_detection.csv", index=False)
    pd.read_csv(analysis_dir / "baseline_comparison_summary.csv").to_csv(table_dir / "table2_external_baselines.csv", index=False)
    pd.read_csv(analysis_dir / "computational_cost_summary.csv").to_csv(table_dir / "table3_computational_cost.csv", index=False)


def write_readme(output_dir: Path) -> None:
    text = """# IEEE Paper Assets

Prepared from `results/lfses_mahalanobis_main_analysis`.

## Figures

- `fig1_system_overview`: system overview.
- `fig2_energy_separation`: normal/attack Mahalanobis energy and family-wise attack energy with q99 threshold.
- `fig3_descriptor_ablation`: descriptor ablation with F1 and validation FPR.
- `fig4_whitened_contribution`: covariance-whitened top-k feature contribution.

## Tables

- `table1_main_detection.tex`: main LFSES--Mahalanobis detection performance.
- `table2_external_baselines.tex`: external baseline comparison.
- `table3_computational_cost.tex`: energy-head computational cost.

Each figure is saved as PDF and PNG. Tables are exported as LaTeX and CSV.
"""
    write_text(output_dir / "README.md", text)


def run(args: argparse.Namespace) -> None:
    figures_dir = args.output_dir / "figures"
    tables_dir = args.output_dir / "tables"
    figure_system_overview(figures_dir)
    figure_energy_separation(args.analysis_dir, figures_dir)
    figure_descriptor_ablation(args.analysis_dir, figures_dir)
    figure_contribution(args.analysis_dir, figures_dir)
    table_main_detection(args.analysis_dir, tables_dir)
    table_baselines(args.analysis_dir, tables_dir)
    table_cost(args.analysis_dir, tables_dir)
    write_csv_summaries(args.analysis_dir, tables_dir)
    write_readme(args.output_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare IEEE-style paper figures and tables.")
    parser.add_argument("--analysis-dir", type=Path, default=DEFAULT_ANALYSIS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run(args)
    print(f"figures={args.output_dir / 'figures'}")
    print(f"tables={args.output_dir / 'tables'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
