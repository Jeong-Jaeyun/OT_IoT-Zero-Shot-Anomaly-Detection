from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fusion.cross_coupling import compute_cross_terms
from fusion.lf_descriptor import build_lf_descriptor
from graph.feature_extractor import compute_node_features
from graph.graph_builder import build_adjacency, canonical_5tuple, count_deduplicated_connections
from graph.laplacian import compute_laplacian
from graph.node_indexer import build_node_index
from models.mahalanobis import SpectralMahalanobisEnergy
from models.qbm import QuantumBoltzmannModel
from pipeline import (
    _compute_graph_density,
    _validate_mahalanobis_threshold_contract,
    compute_descriptor_correlation_matrix,
    compute_descriptor_direction_summary,
)
from experiments.ablation import _set_ablation_roots, ablation_experiments, descriptor_ablation_experiments
from spectral.chebyshev import ChebyshevSpectralTransformer, ExactEigenSpectralTransformer, build_spectral_transformer
from spectral.descriptor import build_spectral_descriptor
from spectral.eigendecomp import spectral_decompose_operator
from spectral.gft import graph_fourier_transform
from temporal.fft import compute_node_feature_bins, compute_node_fft, compute_temporal_energy_spectrum
from temporal.temporal_descriptor import build_temporal_descriptor


def _synthetic_window() -> pd.DataFrame:
    start = pd.Timestamp("2026-01-01T00:00:00")
    rows = [
        ("10.0.0.1", "10.0.0.2", 1000, 502, "tcp", 8, 800, 0.10, "CONN", 0),
        ("10.0.0.2", "10.0.0.1", 502, 1000, "tcp", 7, 700, 0.11, "CONN", 1),
        ("10.0.0.1", "10.0.0.2", 1001, 502, "tcp", 2, 120, 0.20, "S0", 2),
        ("10.0.0.3", "10.0.0.2", 1200, 502, "udp", 1, 60, 0.05, "CONN", 6),
    ]
    frame = pd.DataFrame.from_records(
        rows,
        columns=[
            "src_ip",
            "dst_ip",
            "src_port",
            "dst_port",
            "protocol",
            "packets",
            "bytes",
            "duration",
            "state",
            "offset_sec",
        ],
    )
    frame["timestamp"] = [start + pd.Timedelta(seconds=int(value)) for value in frame["offset_sec"]]
    frame["label"] = "normal"
    frame.attrs["window_start"] = start
    frame.attrs["window_end"] = start + pd.Timedelta(seconds=30)
    return frame.drop(columns=["offset_sec"])


def test_canonical_dedup() -> None:
    forward = canonical_5tuple("10.0.0.1", "10.0.0.2", 1000, 502, "TCP")
    reverse = canonical_5tuple("10.0.0.2", "10.0.0.1", 502, 1000, "tcp")
    assert forward == reverse

    window = _synthetic_window()
    node_to_idx = build_node_index(window)
    adjacency = build_adjacency(window, node_to_idx=node_to_idx)
    i = node_to_idx["10.0.0.1"]
    j = node_to_idx["10.0.0.2"]
    assert np.isclose(adjacency[i, j], np.log1p(2.0))
    assert count_deduplicated_connections(window) == 3


def test_lf_descriptor_dimension() -> None:
    window = _synthetic_window()
    node_to_idx = build_node_index(window)
    adjacency = build_adjacency(window, node_to_idx=node_to_idx)
    features = compute_node_features(window, node_to_idx=node_to_idx, zscore=False)
    laplacian = compute_laplacian(adjacency)
    eigenvalues, eigenvectors, _ = spectral_decompose_operator(laplacian)
    assert np.all(np.diff(eigenvalues) >= 0.0)
    x_hat = graph_fourier_transform(eigenvectors, features)
    spatial = build_spectral_descriptor(eigenvalues=eigenvalues, X_hat=x_hat, k=16)
    assert "spectral_entropy_active_support" in spatial
    assert spatial["spectral_support_size"] >= 0
    assert np.array_equal(spatial["selected_lambda"], spatial["lambda_k"])
    assert np.array_equal(spatial["selected_mode_energy"], spatial["signal_energy_per_band"])
    assert np.array_equal(spatial["selected_mode_indices"], spatial["selected_indices"])

    X_bins = compute_node_feature_bins(window, node_to_idx=node_to_idx, tau=8, zscore=False)
    temporal_energy = compute_temporal_energy_spectrum(X_bins, fft_window="hann")
    assert compute_node_fft(X_bins, fft_window="hann").shape == compute_node_fft(X_bins, fft_window="none").shape
    temporal = build_temporal_descriptor(temporal_energy["temporal_energy"], tau=8)
    assert "temporal_entropy_active_support" in temporal
    assert np.array_equal(
        temporal["ordered_frequency_energy"],
        temporal["temporal_energy"],
    )
    assert np.array_equal(temporal["descriptor"][4:], temporal["ordered_frequency_energy"])
    assert np.all(np.diff(temporal["top_frequency_energy"]) <= 0.0)
    cross = compute_cross_terms(spatial, temporal)
    lf = build_lf_descriptor(spatial["descriptor"], temporal["descriptor"], cross["descriptor"])
    assert lf["dimension"] == 47
    assert lf["groups"] == (
        "spatial_core",
        "spatial_lambda",
        "spatial_energy",
        "temporal_core",
        "temporal_frequency",
        "cross",
    )


def test_spectral_descriptor_default_selection_strategy() -> None:
    eigenvalues = np.arange(10, dtype=float)
    mode_energy = np.arange(1, 11, dtype=float)
    spatial = build_spectral_descriptor(eigenvalues=eigenvalues, X_hat=None, mode_energy=mode_energy, k=4)

    assert np.array_equal(spatial["selected_indices"], np.array([0, 1, 8, 9]))
    assert np.array_equal(spatial["selected_lambda"][:4], np.array([0.0, 1.0, 8.0, 9.0]))


def test_spectral_transformer_primary_path_exact() -> None:
    base_config = {
        "spectral": {"mode": "exact", "k_modes": 4, "epsilon": 1e-8, "sparse_threshold": 256},
        "laplacian": {"type": "normalized", "self_loop_epsilon": 1e-3},
        "graph": {"mode": "symmetrized"},
    }
    exact_transformer = build_spectral_transformer(base_config)
    assert isinstance(exact_transformer, ExactEigenSpectralTransformer)

    adjacency = np.array(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
        ]
    )
    node_features = np.array(
        [
            [1.0, 0.0],
            [0.5, 1.0],
            [0.0, 0.5],
        ]
    )
    spectral_result = exact_transformer.fit_transform(adjacency, node_features)
    assert spectral_result["approximate"] is False
    assert spectral_result["eigenvectors"] is not None
    assert spectral_result["x_hat"].shape == node_features.shape
    assert spectral_result["decomposition"] in {"eigh", "svd"}

    chebyshev_config = {
        "spectral": {"mode": "chebyshev", "k_modes": 4, "epsilon": 1e-8, "sparse_threshold": 256},
        "laplacian": {"type": "normalized", "self_loop_epsilon": 1e-3},
        "graph": {"mode": "symmetrized"},
    }
    chebyshev_transformer = build_spectral_transformer(chebyshev_config)
    assert isinstance(chebyshev_transformer, ChebyshevSpectralTransformer)


def test_lf_descriptor_group_dimensions() -> None:
    spatial = np.arange(36, dtype=float)
    temporal = np.arange(8, dtype=float)
    cross = np.arange(3, dtype=float)
    core_groups = ["spatial_core", "temporal_core", "cross"]

    a0 = build_lf_descriptor(spatial, temporal, cross, descriptor_groups=core_groups)
    a1 = build_lf_descriptor(spatial, temporal, cross, descriptor_groups=core_groups + ["spatial_lambda"])
    a2 = build_lf_descriptor(spatial, temporal, cross, descriptor_groups=core_groups + ["spatial_energy"])
    a3 = build_lf_descriptor(spatial, temporal, cross, descriptor_groups=core_groups + ["temporal_frequency"])
    full = build_lf_descriptor(spatial, temporal, cross)
    legacy_spatial = build_lf_descriptor(spatial, temporal, cross, components=["spatial"])
    compact = build_lf_descriptor(spatial, temporal, cross, descriptor_mode="compact")
    mode_full = build_lf_descriptor(spatial, temporal, cross, descriptor_mode="full")

    assert a0["dimension"] == 11
    assert a1["dimension"] == 27
    assert a2["dimension"] == 27
    assert a3["dimension"] == 15
    assert full["dimension"] == 47
    assert compact["dimension"] == 11
    assert compact["descriptor_mode"] == "compact"
    assert mode_full["dimension"] == 47
    assert mode_full["descriptor_mode"] == "full"
    assert legacy_spatial["dimension"] == 36
    assert legacy_spatial["groups"] == ("spatial_core", "spatial_lambda", "spatial_energy")
    assert a0["group_dimensions"] == {"spatial_core": 4, "temporal_core": 4, "cross": 3}


def test_graph_monitoring_helpers() -> None:
    assert np.isclose(_compute_graph_density(num_nodes=4, num_edges=3), 0.5)
    assert np.isclose(3 / max(1, 6), 0.5)


def test_ablation_experiment_definitions() -> None:
    descriptor_experiments = descriptor_ablation_experiments()
    names = [experiment["name"] for experiment in descriptor_experiments]
    assert names == ["A0_core", "A1_core_lambda", "A2_core_energy", "A3_core_frequency", "A4_full"]
    for experiment in descriptor_experiments:
        assert "descriptor_groups" in experiment["fusion"]
    all_names = [experiment["name"] for experiment in ablation_experiments()]
    assert all_names == [
        "A0_core",
        "A1_core_lambda",
        "A2_core_energy",
        "A3_core_frequency",
        "A4_full",
        "T0_full_fft_none",
        "T1_full_fft_hann",
    ]
    config = {
        "project": {"output_root": "outputs", "artifact_root": "artifacts"},
        "data": {"output_dir": "data/processed"},
    }
    _set_ablation_roots(config, config, "A0_core")
    assert config["project"]["output_root"].endswith("outputs\\ablation\\A0_core") or config["project"]["output_root"].endswith("outputs/ablation/A0_core")
    assert config["project"]["artifact_root"].endswith("artifacts\\ablation\\A0_core") or config["project"]["artifact_root"].endswith("artifacts/ablation/A0_core")


def test_mahalanobis_energy() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(80, 47))
    model = SpectralMahalanobisEnergy().fit(X)
    assert model.covariance_eigenvalues_ is not None
    assert np.all(np.diff(model.covariance_eigenvalues_) >= 0.0)
    scores = model.free_energy(X)
    assert scores.shape == (80,)
    assert np.all(np.isfinite(scores))
    assert model.threshold(fpr=0.01, method="chi2") > 0.0
    assert model.threshold(fpr=0.01, method="empirical") > 0.0


def test_mahalanobis_threshold_contract_and_direction_summary() -> None:
    _validate_mahalanobis_threshold_contract(
        {"composition": "free_energy_only", "free_energy_normalization": "none", "size_adjustment": "none"},
        "chi2",
    )
    try:
        _validate_mahalanobis_threshold_contract(
            {"composition": "free_energy_plus_band_ratio", "free_energy_normalization": "none", "size_adjustment": "none"},
            "chi2",
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Expected invalid Mahalanobis chi2 threshold contract to fail")

    scores_df = pd.DataFrame(
        {
            "label": [0, 0, 1, 1],
            "evaluation_included": [True, True, True, True],
            "spectral_entropy": [0.1, 0.2, 0.4, 0.6],
            "temporal_entropy": [0.2, 0.2, 0.5, 0.7],
            "temporal_band_ratio": [0.2, 0.3, 0.8, 0.9],
            "cross_energy": [1.0, 1.5, 2.0, 3.0],
            "cross_ratio": [0.02, 0.06, 0.32, 0.54],
            "free_energy": [2.0, 3.0, 5.0, 7.0],
            "band_ratio": [0.1, 0.2, 0.4, 0.6],
        }
    )
    summary = compute_descriptor_direction_summary(scores_df)
    assert list(summary["metric"]) == ["spectral_entropy", "temporal_entropy", "cross_energy", "free_energy"]
    assert set(summary["direction"]) == {"attack_higher"}
    corr = compute_descriptor_correlation_matrix(scores_df)
    assert {"band_ratio", "temporal_band_ratio", "cross_ratio"}.issubset(set(corr.columns))
    assert np.isclose(float(corr.loc["band_ratio", "band_ratio"]), 1.0)


def test_qiskit_qbm_circuit_simulation() -> None:
    try:
        QuantumBoltzmannModel._require_qiskit()
    except ImportError:
        return

    rng = np.random.default_rng(7)
    X = rng.normal(size=(24, 47))
    model = QuantumBoltzmannModel(
        n_qubits=3,
        entanglement_layers=1,
        include_pair_observables=True,
        random_state=7,
    ).fit(X)
    circuit = model.build_circuit(X[0])
    quantum_features = model.quantum_expectation_features(X[:3])
    scores = model.free_energy(X[:3])

    assert circuit.num_qubits == 3
    assert quantum_features.shape == (3, 6)
    assert scores.shape == (3,)
    assert np.all(np.isfinite(scores))


def main() -> None:
    test_canonical_dedup()
    test_lf_descriptor_dimension()
    test_spectral_descriptor_default_selection_strategy()
    test_spectral_transformer_primary_path_exact()
    test_lf_descriptor_group_dimensions()
    test_graph_monitoring_helpers()
    test_ablation_experiment_definitions()
    test_mahalanobis_energy()
    test_mahalanobis_threshold_contract_and_direction_summary()
    test_qiskit_qbm_circuit_simulation()
    print("proof_unit sanity checks passed")


if __name__ == "__main__":
    main()
