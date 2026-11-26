"""IBM Quantum Hardware Verification Script (+5 Bonus).

Submits a small batch of 10 kernel overlap circuits U_phi(x_i) * U_phi(x_j)^dagger
to the least-busy real IBM Quantum QPU using QiskitRuntimeService and SamplerV2,
and records backend.name, job_id, and measured kernel fidelities in hardware_proof.txt.

Usage:
    export IBM_QUANTUM_TOKEN="YOUR_PROVIDED_API_TOKEN"
    python ibm_hardware_bonus.py
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService
from qiskit_ibm_runtime import SamplerV2 as Sampler
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import MinMaxScaler, RobustScaler

from quantum_kernel import build_feature_map

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
ENV_PATH = HERE / ".env"
SEED = 42
K_QUBITS = 5
M_LANDMARKS = 400
NUM_PAIRS = 10
SHOTS = 1024


def load_env_file(env_path: Path = ENV_PATH) -> None:
    """Load KEY=VALUE pairs from a local .env file without extra dependencies."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def prepare_sample_pairs(
    k_qubits: int = K_QUBITS,
    m_landmarks: int = M_LANDMARKS,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Prepare scaled validation and landmark points matching train_qiskit_kernel.py."""
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "validation.csv")
    feature_cols = [c for c in train_df.columns if c not in ("sample_id", "label")]

    robust = RobustScaler()
    X_train_rob = np.clip(
        robust.fit_transform(train_df[feature_cols].values), -5.0, 5.0
    )
    X_val_rob = np.clip(robust.transform(val_df[feature_cols].values), -5.0, 5.0)

    angle_scaler = MinMaxScaler(feature_range=(0.0, np.pi))
    X_train_ang = angle_scaler.fit_transform(X_train_rob)
    X_val_ang = angle_scaler.transform(X_val_rob)

    y_train = train_df["label"].values
    mi_scores = mutual_info_classif(X_train_ang, y_train, random_state=SEED)
    top_idx = np.argsort(mi_scores)[::-1][:k_qubits]
    selected_features = [feature_cols[i] for i in top_idx]

    X_train_k = X_train_ang[:, top_idx]
    X_val_k = X_val_ang[:, top_idx]

    sss = StratifiedShuffleSplit(n_splits=1, train_size=m_landmarks, random_state=SEED)
    landmark_idx, _ = next(sss.split(X_train_k, y_train))
    return X_val_k, X_train_k[landmark_idx], selected_features


def main() -> None:
    load_env_file()
    token = (
        os.environ.get("IBM_QUANTUM_TOKEN")
        or os.environ.get("TOKEN_API_KEY")
        or ""
    ).strip()
    if not token or token in {"YOUR_PROVIDED_API_TOKEN", "TOKEN-API-KEY"}:
        raise ValueError(
            f"Missing IBM Quantum token. Add IBM_QUANTUM_TOKEN=... to {ENV_PATH} "
            "or export IBM_QUANTUM_TOKEN in your shell."
        )

    print(f"Using IBM Quantum token ending in ...{token[-4:]}")
    channel = os.environ.get("IBM_QUANTUM_CHANNEL", "ibm_quantum_platform")
    instance = os.environ.get(
        "IBM_QUANTUM_INSTANCE",
        "crn:v1:bluemix:public:quantum-computing:us-east:a/d2c50f33c43a44abb94280706332351d:11a9a4d4-8e77-424e-8632-1fbe86d0207f::",
    )
    service = QiskitRuntimeService(
        channel=channel,
        token=token,
        instance=instance,
    )

    backend = service.least_busy(
        operational=True,
        simulator=False,
        min_num_qubits=K_QUBITS,
    )
    print("Selected backend:", backend.name)

    X_val_k, X_landmarks, selected_features = prepare_sample_pairs()
    fmap = build_feature_map(num_qubits=K_QUBITS, reps=1, entanglement="linear")
    params = sorted(fmap.parameters, key=lambda p: p.name)

    circuits = []
    for i in range(NUM_PAIRS):
        qc_i = fmap.assign_parameters(dict(zip(params, X_val_k[i])))
        qc_j = fmap.assign_parameters(dict(zip(params, X_landmarks[i]))).inverse()
        overlap_qc = QuantumCircuit(K_QUBITS)
        overlap_qc.compose(qc_i, inplace=True)
        overlap_qc.compose(qc_j, inplace=True)
        overlap_qc.measure_all()
        circuits.append(overlap_qc)

    pm = generate_preset_pass_manager(backend=backend, optimization_level=1)
    isa_circuits = pm.run(circuits)

    sampler = Sampler(mode=backend)
    job = sampler.run(isa_circuits, shots=SHOTS)
    job_id = job.job_id()
    print("SUBMITTED HARDWARE JOB ID:", job_id)

    result = job.result()
    zero_state = "0" * K_QUBITS
    lines = [
        f"Selected backend: {backend.name}",
        f"Job ID: {job_id}",
        f"Selected features ({K_QUBITS} qubits): {selected_features}",
        f"Shots per circuit: {SHOTS}",
        "",
    ]

    for idx, pub_res in enumerate(result):
        counts = pub_res.data.meas.get_counts()
        kernel_val = counts.get(zero_state, 0) / float(SHOTS)
        line = f"Pair {idx}: hardware kernel = {kernel_val:.4f}"
        print(line)
        lines.append(line)

    proof_path = HERE / "hardware_proof.txt"
    proof_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved hardware proof to {proof_path}")


if __name__ == "__main__":
    main()
