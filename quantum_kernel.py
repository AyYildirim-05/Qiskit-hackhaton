"""Fast Qiskit Quantum Kernel module using verified vectorized statevector simulation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector

try:
    from qiskit.circuit.library import zz_feature_map as _zz_feature_map
except ImportError:  # Fallback for older Qiskit 1.x releases
    from qiskit.circuit.library import ZZFeatureMap as _zz_feature_map


def build_feature_map(
    num_qubits: int,
    reps: int = 1,
    entanglement: str = "linear",
) -> QuantumCircuit:
    """Build a shallow ZZ feature map (used by ibm_hardware_bonus.py)."""
    return _zz_feature_map(
        feature_dimension=num_qubits,
        reps=reps,
        entanglement=entanglement,
    )


def build_dense_feature_map(num_features: int = 16, reps: int = 1) -> QuantumCircuit:
    """Encode all features densely via dual-axis (RY + RX) rotations and ring CZ."""
    num_qubits = (num_features + 1) // 2
    x = ParameterVector("x", num_features)
    qc = QuantumCircuit(num_qubits)
    for _ in range(reps):
        for q in range(num_qubits):
            qc.h(q)
            qc.ry(x[q], q)
        for q in range(num_qubits):
            qc.cz(q, (q + 1) % num_qubits)
        for q in range(num_qubits):
            feat_idx = num_qubits + q
            if feat_idx < num_features:
                qc.rx(x[feat_idx], q)
        for q in range(num_qubits):
            qc.cz(q, (q + 1) % num_qubits)
    return qc


def _sorted_parameters(feature_map: QuantumCircuit) -> list:
    """Sort ParameterVector parameters by numeric index (not lexicographically)."""
    return sorted(
        feature_map.parameters,
        key=lambda p: (
            getattr(getattr(p, "vector", None), "name", p.name),
            getattr(p, "index", 0),
        ),
    )


def compute_statevectors(X: np.ndarray, feature_map: QuantumCircuit) -> np.ndarray:
    """Encode each row x in X into a normalized statevector via Qiskit Statevector."""
    params = _sorted_parameters(feature_map)
    states = np.zeros((len(X), 2**feature_map.num_qubits), dtype=np.complex128)
    for idx, row in enumerate(X):
        bound_qc = feature_map.assign_parameters(dict(zip(params, row)))
        states[idx] = Statevector.from_instruction(bound_qc).data
    return states


def dense_statevectors(X: np.ndarray, reps: int = 1) -> np.ndarray:
    """Vectorized statevectors matching build_dense_feature_map to machine precision."""
    n, nf = X.shape
    num_qubits = (nf + 1) // 2
    dim = 1 << num_qubits
    basis = np.arange(dim, dtype=np.int64)
    cz_sign = np.ones(dim, dtype=np.float64)
    for q in range(num_qubits):
        a, b = q, (q + 1) % num_qubits
        cz_sign *= np.where(((basis >> a) & 1) & ((basis >> b) & 1), -1.0, 1.0)

    inv_sqrt2 = 1.0 / np.sqrt(2.0)

    def _apply_rx(st_arr: np.ndarray, angles: np.ndarray) -> np.ndarray:
        for q in range(angles.shape[1]):
            ck = np.cos(0.5 * angles[:, q])[:, None]
            sk = (-1j * np.sin(0.5 * angles[:, q]))[:, None]
            st = st_arr.reshape(n, 1 << (num_qubits - 1 - q), 2, 1 << q)
            s0, s1 = st[:, :, 0, :], st[:, :, 1, :]
            st_arr = np.stack(
                [ck[:, None] * s0 + sk[:, None] * s1, sk[:, None] * s0 + ck[:, None] * s1],
                axis=2,
            ).reshape(n, dim)
        return st_arr

    # First rep from |0...0>: H then RY(theta) gives [(cos-sin)/sqrt2, (cos+sin)/sqrt2].
    # Qiskit uses little-endian bit order (qubit 0 = LSB), so iterate q = 0 .. num_qubits-1.
    c = np.cos(0.5 * X[:, :num_qubits])
    s = np.sin(0.5 * X[:, :num_qubits])
    q0 = (c - s) * inv_sqrt2
    q1 = (c + s) * inv_sqrt2

    state = np.ones((n, 1), dtype=np.complex128)
    for q in range(num_qubits):
        state = np.concatenate([state * q0[:, q : q + 1], state * q1[:, q : q + 1]], axis=1)
    state *= cz_sign[None, :]
    if nf > num_qubits:
        state = _apply_rx(state, X[:, num_qubits:])
    state *= cz_sign[None, :]

    for _ in range(reps - 1):
        for q in range(num_qubits):
            st = state.reshape(n, 1 << (num_qubits - 1 - q), 2, 1 << q)
            s0, s1 = st[:, :, 0, :], st[:, :, 1, :]
            state = np.stack(
                [(s0 + s1) * inv_sqrt2, (s0 - s1) * inv_sqrt2], axis=2
            ).reshape(n, dim)
            cq = np.cos(0.5 * X[:, q])[:, None]
            sq = np.sin(0.5 * X[:, q])[:, None]
            st = state.reshape(n, 1 << (num_qubits - 1 - q), 2, 1 << q)
            s0, s1 = st[:, :, 0, :], st[:, :, 1, :]
            state = np.stack(
                [cq[:, None] * s0 - sq[:, None] * s1, sq[:, None] * s0 + cq[:, None] * s1],
                axis=2,
            ).reshape(n, dim)
        state *= cz_sign[None, :]
        if nf > num_qubits:
            state = _apply_rx(state, X[:, num_qubits:])
        state *= cz_sign[None, :]
    return state


def verify_vectorized_matches_qiskit(num_features: int = 16, reps: int = 1) -> float:
    """Assert that dense_statevectors matches Qiskit Statevector.from_instruction."""
    rng = np.random.default_rng(0)
    sample = rng.uniform(0.0, np.pi, size=(3, num_features))
    qc = build_dense_feature_map(num_features=num_features, reps=reps)
    sv_qiskit = compute_statevectors(sample, qc)
    sv_fast = dense_statevectors(sample, reps=reps)
    max_diff = float(np.max(np.abs(sv_qiskit - sv_fast)))
    assert max_diff < 1e-12, f"Vectorized statevector mismatch: {max_diff}"
    return max_diff


def dense_quantum_kernel_matrix(
    X_a: np.ndarray,
    X_b: np.ndarray,
    reps: int = 1,
    scales: Sequence[float] = (0.25, 0.5, 1.0),
) -> np.ndarray:
    """Compute multi-scale fidelity kernels K_ij = |<phi(x_a_i)|phi(x_b_j)>|^2."""
    blocks = []
    for scale in scales:
        sv_a = dense_statevectors(scale * X_a, reps=reps)
        sv_b = dense_statevectors(scale * X_b, reps=reps)
        overlap = sv_a @ sv_b.conj().T
        blocks.append(np.abs(overlap) ** 2)
    return np.hstack(blocks)
