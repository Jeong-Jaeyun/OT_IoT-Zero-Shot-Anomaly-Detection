from __future__ import annotations

import pickle
from abc import ABC, abstractmethod

import numpy as np

from models.energy import sigmoid, softplus


class EnergyModelBase(ABC):
    @abstractmethod
    def fit(self, X_normal: np.ndarray) -> None:
        raise NotImplementedError

    @abstractmethod
    def free_energy(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def score(self, X: np.ndarray, band_ratio: np.ndarray, alpha: float) -> np.ndarray:
        raise NotImplementedError

    def save(self, path: str) -> None:
        with open(path, "wb") as file_obj:
            pickle.dump(self, file_obj)

    @classmethod
    def load(cls, path: str) -> "EnergyModelBase":
        with open(path, "rb") as file_obj:
            model = pickle.load(file_obj)
        if not isinstance(model, EnergyModelBase):
            raise TypeError("Loaded object is not an EnergyModelBase instance")
        return model


class RBMFreeEnergyModel(EnergyModelBase):
    """Secondary nonlinear energy backend for LF descriptor ablations."""

    def __init__(
        self,
        hidden_dim: int = 16,
        learning_rate: float = 0.001,
        epochs: int = 100,
        batch_size: int = 64,
        cd_k: int = 1,
        weight_decay: float = 1e-4,
        gaussian_noise_std: float = 0.05,
        epsilon: float = 1e-8,
        random_state: int = 42,
    ) -> None:
        self.hidden_dim = int(hidden_dim)
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.cd_k = int(cd_k)
        self.weight_decay = float(weight_decay)
        self.gaussian_noise_std = float(gaussian_noise_std)
        self.epsilon = float(epsilon)
        self.random_state = int(random_state)

        self.W: np.ndarray | None = None
        self.visible_bias: np.ndarray | None = None
        self.hidden_bias: np.ndarray | None = None
        self.free_energy_mean_: float | None = None
        self.free_energy_std_: float | None = None
        self.loss_history_: list[float] = []

    def _initialize(self, n_visible: int) -> None:
        rng = np.random.default_rng(self.random_state)
        self.W = rng.normal(loc=0.0, scale=0.01, size=(n_visible, self.hidden_dim))
        self.visible_bias = np.zeros(n_visible, dtype=float)
        self.hidden_bias = np.zeros(self.hidden_dim, dtype=float)

    def _hidden_probabilities(self, X: np.ndarray) -> np.ndarray:
        assert self.W is not None and self.hidden_bias is not None
        return sigmoid(X @ self.W + self.hidden_bias)

    def _sample_hidden(self, probabilities: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return (rng.random(probabilities.shape) < probabilities).astype(float)

    def _negative_visible(self, hidden_states: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        assert self.W is not None and self.visible_bias is not None
        visible_mean = hidden_states @ self.W.T + self.visible_bias
        if self.gaussian_noise_std <= 0.0:
            return visible_mean
        noise = rng.normal(loc=0.0, scale=self.gaussian_noise_std, size=visible_mean.shape)
        return visible_mean + noise

    def fit(self, X_normal: np.ndarray) -> None:
        if X_normal.ndim != 2:
            raise ValueError("X_normal must be a 2D array")
        if X_normal.shape[0] == 0:
            raise ValueError("X_normal is empty")

        n_samples, n_visible = X_normal.shape
        self._initialize(n_visible=n_visible)
        assert self.W is not None and self.visible_bias is not None and self.hidden_bias is not None

        rng = np.random.default_rng(self.random_state)
        batch_size = min(self.batch_size, n_samples)

        for _ in range(self.epochs):
            indices = rng.permutation(n_samples)
            epoch_error = 0.0

            for batch_start in range(0, n_samples, batch_size):
                batch_indices = indices[batch_start : batch_start + batch_size]
                v_pos = X_normal[batch_indices]

                ph_pos = self._hidden_probabilities(v_pos)
                h_states = self._sample_hidden(ph_pos, rng)
                v_neg = v_pos.copy()

                for _ in range(max(1, self.cd_k)):
                    v_neg = self._negative_visible(h_states, rng)
                    ph_neg = self._hidden_probabilities(v_neg)
                    h_states = self._sample_hidden(ph_neg, rng)

                ph_neg = self._hidden_probabilities(v_neg)
                batch_scale = float(v_pos.shape[0])

                positive_grad = (v_pos.T @ ph_pos) / batch_scale
                negative_grad = (v_neg.T @ ph_neg) / batch_scale

                self.W += self.learning_rate * (positive_grad - negative_grad - self.weight_decay * self.W)
                self.visible_bias += self.learning_rate * np.mean(v_pos - v_neg, axis=0)
                self.hidden_bias += self.learning_rate * np.mean(ph_pos - ph_neg, axis=0)

                epoch_error += float(np.mean((v_pos - v_neg) ** 2))

            self.loss_history_.append(epoch_error / max(1, n_samples // batch_size))

        train_energy = self.free_energy(X_normal)
        self.free_energy_mean_ = float(np.mean(train_energy))
        self.free_energy_std_ = float(np.std(train_energy))

    def free_energy(self, X: np.ndarray) -> np.ndarray:
        assert self.W is not None and self.visible_bias is not None and self.hidden_bias is not None
        quadratic = 0.5 * np.sum((X - self.visible_bias) ** 2, axis=1)
        hidden_term = np.sum(softplus(X @ self.W + self.hidden_bias), axis=1)
        return quadratic - hidden_term

    def normalized_free_energy(self, X: np.ndarray) -> np.ndarray:
        if self.free_energy_mean_ is None or self.free_energy_std_ is None:
            raise RuntimeError("Model must be fitted before scoring")
        raw = self.free_energy(X)
        return (raw - self.free_energy_mean_) / (self.free_energy_std_ + self.epsilon)

    def score(self, X: np.ndarray, band_ratio: np.ndarray, alpha: float) -> np.ndarray:
        normalized_energy = self.normalized_free_energy(X)
        return normalized_energy + float(alpha) * np.log1p(np.asarray(band_ratio, dtype=float))


class QuantumBoltzmannModel(EnergyModelBase):
    """Qiskit-backed circuit simulation approximation of a QBM energy basin.

    LF descriptors are angle-encoded into a parameterized quantum circuit. The
    statevector simulator evaluates Pauli-Z and ZZ observables, and a
    Ledoit-Wolf Mahalanobis basin is fitted in that quantum expectation space.
    This keeps the zero-shot normal-only contract while making the backend an
    explicit quantum circuit simulation instead of a pure NumPy RBM formula.
    """

    uses_quantum_circuit = True

    def __init__(
        self,
        n_qubits: int = 6,
        entanglement_layers: int = 2,
        angle_scale: float = np.pi,
        encoding: str = "pca",
        include_pair_observables: bool = True,
        epsilon: float = 1e-8,
        random_state: int = 42,
    ) -> None:
        self.n_qubits = int(n_qubits)
        self.entanglement_layers = int(entanglement_layers)
        self.angle_scale = float(angle_scale)
        self.encoding = str(encoding).strip().lower()
        self.include_pair_observables = bool(include_pair_observables)
        self.epsilon = float(epsilon)
        self.random_state = int(random_state)

        if self.n_qubits <= 0:
            raise ValueError("n_qubits must be positive")
        if self.entanglement_layers < 0:
            raise ValueError("entanglement_layers must be non-negative")

        self.input_mean_: np.ndarray | None = None
        self.input_std_: np.ndarray | None = None
        self.projection_: np.ndarray | None = None
        self.observable_labels_: list[str] | None = None
        self.observable_ops_: list[object] | None = None
        self.energy_model_: object | None = None
        self.quantum_feature_mean_: np.ndarray | None = None
        self.quantum_feature_std_: np.ndarray | None = None

    @staticmethod
    def _require_qiskit():
        try:
            from qiskit import QuantumCircuit
            from qiskit.quantum_info import SparsePauliOp, Statevector
        except ImportError as exc:
            raise ImportError(
                "qiskit is required for QuantumBoltzmannModel. Install qiskit or use "
                "model.type=spectral_mahalanobis/rbm_free_energy."
            ) from exc
        return QuantumCircuit, SparsePauliOp, Statevector

    @property
    def encoding_dim(self) -> int:
        return 2 * self.n_qubits

    def _fit_projection(self, X_scaled: np.ndarray) -> np.ndarray:
        n_features = X_scaled.shape[1]
        encoding_dim = self.encoding_dim
        rng = np.random.default_rng(self.random_state)

        if self.encoding == "random":
            return rng.normal(0.0, 1.0 / np.sqrt(max(1, n_features)), size=(n_features, encoding_dim))
        if self.encoding != "pca":
            raise ValueError(f"Unsupported quantum encoding: {self.encoding}")

        if X_scaled.shape[0] < 2:
            return rng.normal(0.0, 1.0 / np.sqrt(max(1, n_features)), size=(n_features, encoding_dim))

        _, _, vt = np.linalg.svd(X_scaled, full_matrices=False)
        projection = np.zeros((n_features, encoding_dim), dtype=float)
        k_eff = min(encoding_dim, vt.shape[0])
        projection[:, :k_eff] = vt[:k_eff].T
        if k_eff < encoding_dim:
            projection[:, k_eff:] = rng.normal(
                0.0,
                1.0 / np.sqrt(max(1, n_features)),
                size=(n_features, encoding_dim - k_eff),
            )
        return projection

    def _angles(self, x: np.ndarray) -> np.ndarray:
        if self.input_mean_ is None or self.input_std_ is None or self.projection_ is None:
            raise RuntimeError("Model must be fitted before encoding descriptors")
        x = np.asarray(x, dtype=float).reshape(-1)
        scaled = (x - self.input_mean_) / (self.input_std_ + self.epsilon)
        return self.angle_scale * np.tanh(scaled @ self.projection_)

    def build_circuit(self, x: np.ndarray):
        """Build the Qiskit feature-map circuit for one descriptor."""
        QuantumCircuit, _, _ = self._require_qiskit()
        angles = self._angles(x)
        ry_angles = angles[: self.n_qubits]
        rz_angles = angles[self.n_qubits : 2 * self.n_qubits]

        circuit = QuantumCircuit(self.n_qubits, name="lf_qbm_feature_map")
        for qubit in range(self.n_qubits):
            circuit.ry(float(ry_angles[qubit]), qubit)
            circuit.rz(float(rz_angles[qubit]), qubit)

        for layer in range(self.entanglement_layers):
            for qubit in range(self.n_qubits - 1):
                circuit.cx(qubit, qubit + 1)
            if self.n_qubits > 2:
                circuit.cx(self.n_qubits - 1, 0)
            for qubit in range(self.n_qubits):
                angle_index = (qubit + layer) % angles.size
                circuit.rx(float(0.5 * angles[angle_index]), qubit)
        return circuit

    def simulate_statevector(self, x: np.ndarray):
        """Simulate one encoded descriptor with Qiskit's statevector simulator."""
        _, _, Statevector = self._require_qiskit()
        return Statevector.from_instruction(self.build_circuit(x))

    def _pauli_label(self, active_qubits: tuple[int, ...]) -> str:
        label = ["I"] * self.n_qubits
        for qubit in active_qubits:
            label[self.n_qubits - 1 - int(qubit)] = "Z"
        return "".join(label)

    def _build_observables(self) -> tuple[list[str], list[object]]:
        _, SparsePauliOp, _ = self._require_qiskit()
        labels = [self._pauli_label((qubit,)) for qubit in range(self.n_qubits)]
        if self.include_pair_observables:
            labels.extend(
                self._pauli_label((left, right))
                for left in range(self.n_qubits)
                for right in range(left + 1, self.n_qubits)
            )
        return labels, [SparsePauliOp.from_list([(label, 1.0)]) for label in labels]

    def quantum_expectation_features(self, X: np.ndarray) -> np.ndarray:
        if self.observable_ops_ is None:
            raise RuntimeError("Model must be fitted before quantum feature extraction")
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        rows: list[np.ndarray] = []
        for sample in X:
            state = self.simulate_statevector(sample)
            rows.append(
                np.asarray(
                    [float(np.real(state.expectation_value(observable))) for observable in self.observable_ops_],
                    dtype=float,
                )
            )
        return np.vstack(rows)

    def fit(self, X_normal: np.ndarray) -> "QuantumBoltzmannModel":
        self._require_qiskit()
        X_normal = np.asarray(X_normal, dtype=float)
        if X_normal.ndim != 2 or X_normal.shape[0] == 0:
            raise ValueError("X_normal must be a non-empty 2D array")

        self.input_mean_ = np.mean(X_normal, axis=0)
        self.input_std_ = np.std(X_normal, axis=0)
        self.input_std_ = np.where(self.input_std_ < self.epsilon, 1.0, self.input_std_)
        X_scaled = (X_normal - self.input_mean_) / (self.input_std_ + self.epsilon)
        self.projection_ = self._fit_projection(X_scaled)
        self.observable_labels_, self.observable_ops_ = self._build_observables()

        quantum_features = self.quantum_expectation_features(X_normal)
        self.quantum_feature_mean_ = np.mean(quantum_features, axis=0)
        self.quantum_feature_std_ = np.std(quantum_features, axis=0)
        from models.mahalanobis import SpectralMahalanobisEnergy

        self.energy_model_ = SpectralMahalanobisEnergy(epsilon=self.epsilon).fit(quantum_features)
        return self

    def free_energy(self, X: np.ndarray) -> np.ndarray:
        if self.energy_model_ is None:
            raise RuntimeError("Model must be fitted before scoring")
        quantum_features = self.quantum_expectation_features(X)
        return self.energy_model_.free_energy(quantum_features)

    def score(self, X: np.ndarray, band_ratio: np.ndarray, alpha: float) -> np.ndarray:
        return self.free_energy(X) + float(alpha) * np.log1p(np.asarray(band_ratio, dtype=float))
