#!/usr/bin/env python3
"""Generate paper-facing figures from curated LFSES results."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "results" / "lfses_schedule" / "full_72"
DEFAULT_OUTPUT = ROOT / "results" / "figures"

POLICY_LABELS = {
    "network_only_endpoint": "Network-only",
    "semantic_enhanced_device_phase": "Semantic phase",
    "semantic_enhanced_device_topic": "Semantic topic",
}

COLORBLIND_SAFE = [
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # green
    "#CC79A7",  # reddish purple
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow
    "#000000",  # black
]

POLICY_COLORS = {
    "network_only_endpoint": "#0072B2",
    "semantic_enhanced_device_phase": "#D55E00",
    "semantic_enhanced_device_topic": "#009E73",
}

METRIC_COLORS = {
    "auroc": "#0072B2",
    "auprc": "#56B4E9",
    "f1": "#009E73",
    "recall": "#E69F00",
    "precision": "#D55E00",
}

VARIANT_COLORS = {
    "low": "#56B4E9",
    "medium": "#E69F00",
    "high": "#D55E00",
}

DESCRIPTOR_COLUMNS = [
    "num_nodes",
    "num_edges",
    "graph_density",
    "total_publish_count",
    "total_packet_count",
    "total_payload_energy",
    "mean_payload_size",
    "max_payload_energy",
    "topic_diversity_sum",
    "edge_weight_sum",
    "edge_weight_log_sum",
    "edge_payload_energy",
    "edge_topic_diversity_sum",
]


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "black",
            "axes.linewidth": 0.8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "axes.titleweight": "normal",
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "lines.linewidth": 1.2,
            "patch.linewidth": 0.6,
            "grid.linewidth": 0.35,
            "legend.frameon": False,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save(fig, output_dir: Path, name: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(name).stem
    fig.savefig(output_dir / f"{stem}.png")
    fig.savefig(output_dir / f"{stem}.pdf")
    plt.close(fig)


def ieee_axes(ax) -> None:
    ax.grid(axis="y", color="#d0d0d0", alpha=0.7)
    ax.tick_params(direction="in", length=3, width=0.7)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)


def policy_color(index: int) -> str:
    return COLORBLIND_SAFE[index % len(COLORBLIND_SAFE)]


def categorical_colors(count: int) -> list[str]:
    return [COLORBLIND_SAFE[index % len(COLORBLIND_SAFE)] for index in range(count)]


def policy_metrics(results_root: Path, output_dir: Path) -> None:
    summary = pd.read_csv(results_root / "summary.csv")
    metrics = ["auroc", "auprc", "f1", "recall", "precision"]
    x = np.arange(len(summary))
    width = 0.14
    fig, ax = plt.subplots(figsize=(7.16, 2.6))
    for offset, metric in enumerate(metrics):
        ax.bar(
            x + (offset - 2) * width,
            summary[metric],
            width=width,
            label=metric.upper(),
            color=METRIC_COLORS[metric],
            edgecolor="black",
            linewidth=0.5,
        )
    ax.set_ylabel("Score")
    ax.set_ylim(0.88, 1.01)
    ax.set_xticks(x)
    ax.set_xticklabels([POLICY_LABELS.get(p, p) for p in summary["policy"]], rotation=10, ha="right")
    ieee_axes(ax)
    ax.legend(ncol=len(metrics), loc="lower center", bbox_to_anchor=(0.5, 1.01), handlelength=1.4)
    save(fig, output_dir, "policy_metrics.png")


def roc_pr_curves(results_root: Path, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.45))
    for index, policy_dir in enumerate(sorted(p for p in results_root.iterdir() if p.is_dir())):
        scores_path = policy_dir / "scores.csv"
        if not scores_path.exists():
            continue
        scores = pd.read_csv(scores_path)
        validation = scores[scores["experiment_split"].eq("validation")].copy()
        y_true = validation["label"].astype(int).to_numpy()
        y_score = validation["energy"].astype(float).to_numpy()
        fpr, tpr, _ = roc_curve(y_true, y_score)
        precision, recall, _ = precision_recall_curve(y_true, y_score)
        label = POLICY_LABELS.get(policy_dir.name, policy_dir.name)
        linestyle = ["-", "--", "-."][index % 3]
        color = POLICY_COLORS.get(policy_dir.name, policy_color(index))
        axes[0].plot(fpr, tpr, linestyle=linestyle, color=color, label=label)
        axes[1].plot(recall, precision, linestyle=linestyle, color=color, label=label)
    axes[0].text(0.04, 0.08, "(a)", transform=axes[0].transAxes)
    axes[0].set_xlabel("FPR")
    axes[0].set_ylabel("TPR")
    ieee_axes(axes[0])
    axes[1].text(0.04, 0.08, "(b)", transform=axes[1].transAxes)
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    ieee_axes(axes[1])
    axes[1].legend(loc="lower left")
    save(fig, output_dir, "roc_pr_curves.png")


def family_recall_heatmap(results_root: Path, output_dir: Path) -> None:
    rows = []
    for policy_dir in sorted(p for p in results_root.iterdir() if p.is_dir()):
        path = policy_dir / "family_summary.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path).dropna(subset=["profile"])
        frame["policy"] = POLICY_LABELS.get(policy_dir.name, policy_dir.name)
        rows.append(frame[["policy", "profile", "attack_recall"]])
    data = pd.concat(rows, ignore_index=True)
    pivot = data.pivot(index="policy", columns="profile", values="attack_recall")
    fig, ax = plt.subplots(figsize=(7.16, 2.8))
    image = ax.imshow(pivot.to_numpy(dtype=float), aspect="auto", cmap="viridis", vmin=0.90, vmax=1.0)
    ax.set_xlabel("Family")
    ax.set_ylabel("Policy")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    for row in range(pivot.shape[0]):
        for col in range(pivot.shape[1]):
            value = pivot.iloc[row, col]
            color = "white" if value < 0.955 else "black"
            ax.text(col, row, f"{value:.3f}", ha="center", va="center", color=color, fontsize=5.8)
    fig.colorbar(image, ax=ax, label="Attack recall")
    save(fig, output_dir, "family_recall_heatmap.png")


def family_energy_bar(results_root: Path, output_dir: Path, policy: str = "network_only_endpoint") -> None:
    frame = pd.read_csv(results_root / policy / "family_summary.csv").dropna(subset=["profile"])
    frame = frame.sort_values("energy_median", ascending=False)
    fig, ax = plt.subplots(figsize=(7.16, 2.65))
    colors = categorical_colors(len(frame))
    ax.bar(
        frame["profile"],
        np.log10(frame["energy_median"].clip(lower=1e-9)),
        color=colors,
        edgecolor="black",
        linewidth=0.5,
    )
    ax.set_ylabel("log10 median energy")
    ax.set_xlabel("Family")
    ax.tick_params(axis="x", rotation=35)
    ieee_axes(ax)
    save(fig, output_dir, "family_energy_bar.png")


def variant_energy_boxplot(results_root: Path, output_dir: Path, policy: str = "network_only_endpoint") -> None:
    scores = pd.read_csv(results_root / policy / "scores.csv")
    attack = scores[scores["label"].eq(1)].copy()
    order = ["low", "medium", "high"]
    data = [np.log10(attack.loc[attack["variant"].eq(variant), "energy"].clip(lower=1e-9)) for variant in order]
    fig, ax = plt.subplots(figsize=(3.5, 2.45))
    box = ax.boxplot(data, labels=order, patch_artist=True, widths=0.55, showfliers=False)
    for patch, variant in zip(box["boxes"], order):
        patch.set_facecolor(VARIANT_COLORS[variant])
        patch.set_edgecolor("black")
        patch.set_alpha(0.82)
    for median in box["medians"]:
        median.set_color("black")
    ax.set_xlabel("Variant")
    ax.set_ylabel("log10 energy")
    ieee_axes(ax)
    save(fig, output_dir, "variant_energy_boxplot.png")


def score_distribution(results_root: Path, output_dir: Path, policy: str = "network_only_endpoint") -> None:
    scores = pd.read_csv(results_root / policy / "scores.csv")
    validation = scores[scores["experiment_split"].eq("validation")].copy()
    normal = np.log10(validation.loc[validation["label"].eq(0), "energy"].clip(lower=1e-9))
    attack = np.log10(validation.loc[validation["label"].eq(1), "energy"].clip(lower=1e-9))
    threshold = float(np.log10(validation["decision_threshold"].iloc[0]))
    fig, ax = plt.subplots(figsize=(3.5, 2.45))
    bins = 40
    ax.hist(normal, bins=bins, alpha=0.58, label="Normal", density=True, color="#0072B2", edgecolor="none")
    ax.hist(attack, bins=bins, alpha=0.58, label="Attack", density=True, color="#D55E00", edgecolor="none")
    ax.axvline(threshold, color="black", linestyle="--", linewidth=1.5, label="threshold")
    ax.set_xlabel("log10 energy")
    ax.set_ylabel("Density")
    ax.legend()
    ieee_axes(ax)
    save(fig, output_dir, "score_distribution.png")


def energy_spectrum(results_root: Path, output_dir: Path, policy: str = "network_only_endpoint") -> None:
    scores = pd.read_csv(results_root / policy / "scores.csv")
    validation = scores[scores["experiment_split"].eq("validation")].copy()
    threshold = float(validation["decision_threshold"].iloc[0])

    fig, ax = plt.subplots(figsize=(3.5, 2.45))
    for label_value, label_name, color, marker in [
        (0, "Normal", "#0072B2", "o"),
        (1, "Attack", "#D55E00", "^"),
    ]:
        values = validation.loc[validation["label"].eq(label_value), "energy"].clip(lower=1e-9)
        values = np.sort(values.to_numpy(dtype=float))
        ranks = np.arange(1, len(values) + 1) / max(len(values), 1)
        ax.plot(
            ranks,
            np.log10(values),
            color=color,
            marker=marker,
            markevery=max(len(values) // 28, 1),
            markersize=2.5,
            linewidth=1.0,
            label=label_name,
        )
    ax.axhline(np.log10(max(threshold, 1e-9)), color="black", linestyle="--", linewidth=0.9, label="Threshold")
    ax.set_xlabel("Normalized rank")
    ax.set_ylabel("log10 LFSES energy")
    ax.legend(loc="lower right")
    ieee_axes(ax)
    save(fig, output_dir, "energy_spectrum.png")

    fig, ax = plt.subplots(figsize=(3.5, 2.45))
    for index, policy_dir in enumerate(sorted(p for p in results_root.iterdir() if p.is_dir())):
        scores_path = policy_dir / "scores.csv"
        if not scores_path.exists():
            continue
        frame = pd.read_csv(scores_path)
        attack = frame[frame["experiment_split"].eq("validation") & frame["label"].eq(1)]
        values = np.sort(attack["energy"].clip(lower=1e-9).to_numpy(dtype=float))
        ranks = np.arange(1, len(values) + 1) / max(len(values), 1)
        ax.plot(
            ranks,
            np.log10(values),
            color=POLICY_COLORS.get(policy_dir.name, policy_color(index)),
            linestyle=["-", "--", "-."][index % 3],
            label=POLICY_LABELS.get(policy_dir.name, policy_dir.name),
        )
    ax.set_xlabel("Normalized rank")
    ax.set_ylabel("log10 attack energy")
    ax.legend(loc="lower right")
    ieee_axes(ax)
    save(fig, output_dir, "energy_spectrum_by_policy.png")


def descriptor_projection(results_root: Path, output_dir: Path, policy: str = "network_only_endpoint") -> None:
    features = pd.read_csv(results_root / policy / "diagnostic_features.csv")
    columns = [column for column in DESCRIPTOR_COLUMNS if column in features.columns]
    x = features.loc[:, columns].fillna(0.0).to_numpy(dtype=float)
    projected = PCA(n_components=2, random_state=0).fit_transform(StandardScaler().fit_transform(x))
    plot_frame = features.copy()
    plot_frame["PC1"] = projected[:, 0]
    plot_frame["PC2"] = projected[:, 1]

    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    normal = plot_frame[plot_frame["label"].eq(0)]
    attack = plot_frame[plot_frame["label"].eq(1)]
    ax.scatter(normal["PC1"], normal["PC2"], s=8, alpha=0.48, label="Normal", color="#0072B2", edgecolors="none")
    ax.scatter(attack["PC1"], attack["PC2"], s=9, alpha=0.70, label="Attack", color="#D55E00", edgecolors="none")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(loc="upper right")
    ieee_axes(ax)
    save(fig, output_dir, "descriptor_projection.png")

    fig, ax = plt.subplots(figsize=(7.16, 3.2))
    ax.scatter(normal["PC1"], normal["PC2"], s=6, alpha=0.30, color="#7f7f7f", label="Normal", edgecolors="none")
    family_order = sorted(value for value in attack["profile"].dropna().unique() if str(value) != "")
    colors = categorical_colors(len(family_order))
    for index, family in enumerate(family_order):
        group = attack[attack["profile"].eq(family)]
        ax.scatter(group["PC1"], group["PC2"], s=9, alpha=0.76, color=colors[index], label=family, edgecolors="none")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, markerscale=1.2)
    ieee_axes(ax)
    save(fig, output_dir, "descriptor_projection_by_family.png")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate LFSES result figures.")
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    setup_style()
    policy_metrics(args.results_root, args.output_dir)
    roc_pr_curves(args.results_root, args.output_dir)
    family_recall_heatmap(args.results_root, args.output_dir)
    family_energy_bar(args.results_root, args.output_dir)
    variant_energy_boxplot(args.results_root, args.output_dir)
    score_distribution(args.results_root, args.output_dir)
    energy_spectrum(args.results_root, args.output_dir)
    descriptor_projection(args.results_root, args.output_dir)
    print(f"figures={args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
