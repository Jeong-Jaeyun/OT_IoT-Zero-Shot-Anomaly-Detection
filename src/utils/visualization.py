from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils.metrics import precision_recall_curve_data, roc_curve_data


def _label_masks(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(labels, dtype=int)
    return labels == 0, labels == 1


def plot_time_series(df: pd.DataFrame, value_column: str, output_path: str | Path, title: str) -> None:
    plt.figure(figsize=(12, 4))
    plt.plot(df["window_id"], df[value_column], linewidth=1.8)
    attack_mask = df["label"].astype(int) == 1
    if attack_mask.any():
        plt.scatter(df.loc[attack_mask, "window_id"], df.loc[attack_mask, value_column], s=18, alpha=0.8)
    plt.xlabel("Window ID")
    plt.ylabel(value_column)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_descriptor_projection(
    descriptors_scaled: np.ndarray,
    labels: np.ndarray,
    output_path: str | Path,
) -> None:
    if descriptors_scaled.shape[0] < 2:
        return
    centered = descriptors_scaled - descriptors_scaled.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    components = vt[:2].T
    projection = centered @ components
    normal_mask, attack_mask = _label_masks(labels)

    plt.figure(figsize=(7, 6))
    plt.scatter(projection[normal_mask, 0], projection[normal_mask, 1], s=18, alpha=0.7, label="normal")
    if attack_mask.any():
        plt.scatter(projection[attack_mask, 0], projection[attack_mask, 1], s=18, alpha=0.7, label="attack")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("Descriptor Projection")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_roc_pr_curves(y_true: np.ndarray, y_score: np.ndarray, output_path: str | Path) -> None:
    y_true = np.asarray(y_true, dtype=int)
    if y_true.size == 0 or len(np.unique(y_true)) < 2:
        return

    fpr, tpr, _ = roc_curve_data(y_true, y_score)
    precision, recall, _ = precision_recall_curve_data(y_true, y_score)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(fpr, tpr, linewidth=1.8)
    axes[0].set_xlabel("FPR")
    axes[0].set_ylabel("TPR")
    axes[0].set_title("ROC Curve")

    axes[1].plot(recall, precision, linewidth=1.8)
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("PR Curve")

    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_band_energy_boxplot(scores_df: pd.DataFrame, output_path: str | Path) -> None:
    plt.figure(figsize=(8, 4))
    grouped = [
        scores_df.loc[scores_df["label"] == 0, "band_energy_low"].to_numpy(dtype=float),
        scores_df.loc[scores_df["label"] == 0, "band_energy_high"].to_numpy(dtype=float),
        scores_df.loc[scores_df["label"] == 1, "band_energy_low"].to_numpy(dtype=float),
        scores_df.loc[scores_df["label"] == 1, "band_energy_high"].to_numpy(dtype=float),
    ]
    plt.boxplot(grouped, labels=["normal_low", "normal_high", "attack_low", "attack_high"])
    plt.ylabel("Energy")
    plt.title("Low/High Band Energy")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_label_grouped_boxplots(
    scores_df: pd.DataFrame,
    value_columns: list[str],
    output_path: str | Path,
    title: str,
) -> None:
    available = [column for column in value_columns if column in scores_df.columns]
    if not available:
        return

    normal_mask = scores_df["label"].astype(int) == 0
    attack_mask = scores_df["label"].astype(int) == 1
    grouped = []
    labels = []
    for column in available:
        normal_values = scores_df.loc[normal_mask, column].to_numpy(dtype=float)
        attack_values = scores_df.loc[attack_mask, column].to_numpy(dtype=float)
        if normal_values.size:
            grouped.append(normal_values)
            labels.append(f"{column}\nnormal")
        if attack_values.size:
            grouped.append(attack_values)
            labels.append(f"{column}\nattack")
    if not grouped:
        return

    width = max(10, 1.4 * len(grouped))
    plt.figure(figsize=(width, 5))
    plt.boxplot(grouped, labels=labels)
    plt.xticks(rotation=30, ha="right")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


DESCRIPTOR_CORRELATION_COLUMNS = [
    "band_ratio",
    "temporal_band_ratio",
    "cross_ratio",
    "spectral_entropy",
    "temporal_entropy",
    "cross_entropy",
    "band_energy_low",
    "band_energy_high",
    "temporal_band_energy_low",
    "temporal_band_energy_high",
    "cross_energy",
    "spectral_entropy_active_support",
    "temporal_entropy_active_support",
]


def _descriptor_correlation_matrix(scores_df: pd.DataFrame) -> pd.DataFrame:
    available = [column for column in DESCRIPTOR_CORRELATION_COLUMNS if column in scores_df.columns]
    if len(available) < 2:
        return pd.DataFrame()
    numeric = scores_df.loc[:, available].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.dropna(axis=1, how="all")
    if numeric.shape[1] < 2:
        return pd.DataFrame()
    return numeric.corr(method="pearson").fillna(0.0)


def plot_descriptor_correlation_matrix(scores_df: pd.DataFrame, output_path: str | Path) -> None:
    corr = _descriptor_correlation_matrix(scores_df)
    if corr.empty:
        return

    labels = list(corr.columns)
    fig_size = max(7, 0.55 * len(labels) + 3)
    plt.figure(figsize=(fig_size, fig_size))
    plt.imshow(corr.to_numpy(dtype=float), cmap="coolwarm", vmin=-1.0, vmax=1.0)
    plt.xticks(np.arange(len(labels)), labels, rotation=45, ha="right")
    plt.yticks(np.arange(len(labels)), labels)
    plt.colorbar(label="Pearson r")
    plt.title("Descriptor Correlation Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_eigenvalue_profile(descriptors_raw: np.ndarray, labels: np.ndarray, k_modes: int, output_path: str | Path) -> None:
    spatial_offset = 4
    if descriptors_raw.shape[1] < spatial_offset + k_modes:
        return
    eigenvalues = descriptors_raw[:, spatial_offset : spatial_offset + k_modes]
    normal_mask, attack_mask = _label_masks(labels)

    plt.figure(figsize=(10, 4))
    if normal_mask.any():
        plt.plot(eigenvalues[normal_mask].mean(axis=0), label="normal", linewidth=1.8)
    if attack_mask.any():
        plt.plot(eigenvalues[attack_mask].mean(axis=0), label="attack", linewidth=1.8)
    plt.xlabel("Mode")
    plt.ylabel("Eigenvalue")
    plt.title("Top-k Eigenvalue Profile")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_energy_spectrum(descriptors_raw: np.ndarray, labels: np.ndarray, k_modes: int, output_path: str | Path) -> None:
    spatial_offset = 4
    energy_start = spatial_offset + k_modes
    energy_end = energy_start + k_modes
    if descriptors_raw.shape[1] < energy_end:
        return
    energy = descriptors_raw[:, energy_start:energy_end]
    normal_mask, attack_mask = _label_masks(labels)

    plt.figure(figsize=(10, 4))
    if normal_mask.any():
        plt.plot(energy[normal_mask].mean(axis=0), label="normal", linewidth=1.8)
    if attack_mask.any():
        plt.plot(energy[attack_mask].mean(axis=0), label="attack", linewidth=1.8)
    plt.xlabel("Mode")
    plt.ylabel("Energy")
    plt.title("Spectral Energy Redistribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_spectral_heatmap(descriptors_raw: np.ndarray, labels: np.ndarray, k_modes: int, output_path: str | Path) -> None:
    spatial_offset = 4
    energy_start = spatial_offset + k_modes
    energy_end = energy_start + k_modes
    if descriptors_raw.shape[1] < energy_end:
        return
    energy = descriptors_raw[:, energy_start:energy_end]
    normal_mask, attack_mask = _label_masks(labels)
    rows = []
    names = []
    if normal_mask.any():
        rows.append(energy[normal_mask].mean(axis=0))
        names.append("normal")
    if attack_mask.any():
        rows.append(energy[attack_mask].mean(axis=0))
        names.append("attack")
    if not rows:
        return

    matrix = np.vstack(rows)
    plt.figure(figsize=(10, 3 + len(rows)))
    plt.imshow(matrix, aspect="auto", cmap="viridis")
    plt.yticks(np.arange(len(names)), names)
    plt.xlabel("Mode")
    plt.title("Spectral Energy Heatmap")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def generate_all_figures(
    scores_df: pd.DataFrame,
    descriptors_raw: np.ndarray,
    descriptors_scaled: np.ndarray,
    labels: np.ndarray,
    k_modes: int,
    output_dir: str | Path,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_time_series(scores_df, "free_energy", output_dir / "free_energy_trajectory.png", "Free Energy Trajectory")
    plot_time_series(scores_df, "band_ratio", output_dir / "band_ratio_trajectory.png", "Band Ratio Trajectory")
    plot_descriptor_projection(descriptors_scaled, labels, output_dir / "descriptor_projection.png")
    plot_roc_pr_curves(labels, scores_df["collapse_score"].to_numpy(dtype=float), output_dir / "roc_pr_curves.png")
    plot_band_energy_boxplot(scores_df, output_dir / "band_energy_boxplot.png")
    plot_band_energy_boxplot(scores_df, output_dir / "spectral_energy_redistribution_boxplot.png")
    plot_label_grouped_boxplots(
        scores_df,
        ["spectral_entropy", "temporal_entropy", "cross_entropy", "free_energy"],
        output_dir / "descriptor_semantics_boxplot.png",
        "Descriptor Semantics by Label",
    )
    plot_label_grouped_boxplots(
        scores_df,
        [
            "spectral_entropy_active_support",
            "temporal_entropy_active_support",
            "spectral_support_ratio",
            "temporal_support_size",
        ],
        output_dir / "support_entropy_boxplot.png",
        "Support-Aware Entropy Diagnostics",
    )
    plot_label_grouped_boxplots(
        scores_df,
        ["zero_eigenvalue_count", "active_node_ratio", "graph_density"],
        output_dir / "graph_degeneration_boxplot.png",
        "Graph Degeneration Diagnostics",
    )
    plot_descriptor_correlation_matrix(scores_df, output_dir / "descriptor_correlation_matrix.png")
    plot_eigenvalue_profile(descriptors_raw, labels, k_modes, output_dir / "eigenvalue_profile.png")
    plot_energy_spectrum(descriptors_raw, labels, k_modes, output_dir / "energy_spectrum.png")
    plot_spectral_heatmap(descriptors_raw, labels, k_modes, output_dir / "spectral_heatmap.png")
