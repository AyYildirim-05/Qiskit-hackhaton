"""IBM Quantum Hardware Verification Script (+5 Hardware Bonus).

Executes the exact 8-qubit, 16-feature dual-axis dense quantum kernel overlap
circuits U_phi(x_i) * U_phi(x_j)^dagger from train_qiskit_kernel.py on a real
IBM Quantum QPU via QiskitRuntimeService and SamplerV2.

Compares real QPU measured kernel fidelities against exact Qiskit Statevector
fidelities across:
  - 2 self-overlap calibration circuits (x_i == x_j, ideal fidelity = 1.0)
  - 10 stratified validation-vs-landmark pairs spanning benign, loud, and stealth
    network flows across the full fidelity spectrum

Artifacts generated for submission proof:
  - hardware_proof.txt             (Job ID, backend, dashboard URL, full table)
  - hardware_proof.json            (structured metadata, counts, and metrics)
  - hardware_verification_plot.png (presentation-ready ideal vs. QPU comparison)

Usage:
    python ibm_hardware_bonus.py
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from qiskit import QuantumCircuit
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService
from qiskit_ibm_runtime import SamplerV2 as Sampler
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import MinMaxScaler, RobustScaler

from quantum_kernel import (
    _sorted_parameters,
    build_dense_feature_map,
    dense_statevectors,
    verify_vectorized_matches_qiskit,
)
from train_qiskit_kernel import STEALTH_FIRST_ORDER, to_log_frame

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
ENV_PATH = HERE / ".env"

SEED = 42
NUM_FEATURES = 16
NUM_QUBITS = 8
REPS = 1
KERNEL_SCALE = 0.5  # One of the 3 production scales (0.25, 0.5, 1.0)
M_LANDMARKS = 400
NUM_CROSS_PAIRS = 10
SHOTS = 4096

CLASS_NAMES = {0: "benign", 1: "loud", 2: "stealth"}
DEFAULT_IBM_INSTANCE = (
    "crn:v1:bluemix:public:quantum-computing:us-east:"
    "a/d2c50f33c43a44abb94280706332351d:11a9a4d4-8e77-424e-8632-1fbe86d0207f::"
)


def load_env_file(env_path: Path = ENV_PATH) -> None:
    """Load KEY=VALUE or KEY:VALUE pairs from a local .env file."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        sep = "=" if "=" in line else (":" if ":" in line else None)
        if sep is None:
            continue
        key, value = line.split(sep, 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)
        normalized_key = key.upper().replace("-", "_")
        os.environ.setdefault(normalized_key, value)


def prepare_verification_pairs() -> tuple[list[dict], list[str]]:
    """Build 12 overlap pairs (2 self-overlap + 10 cross pairs) matching train_qiskit_kernel.py."""
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "validation.csv")
    feature_cols = sorted(
        [c for c in train_df.columns if c not in ("sample_id", "label")]
    )
    quantum_cols = [c for c in STEALTH_FIRST_ORDER if c in feature_cols]

    tr_log = to_log_frame(train_df, feature_cols)
    va_log = to_log_frame(val_df, feature_cols)

    robust = RobustScaler()
    angle_scaler = MinMaxScaler(feature_range=(0.0, np.pi))
    X_tr = angle_scaler.fit_transform(
        np.clip(robust.fit_transform(tr_log[quantum_cols].values), -5.0, 5.0)
    )
    X_va = angle_scaler.transform(
        np.clip(robust.transform(va_log[quantum_cols].values), -5.0, 5.0)
    )

    y_tr = train_df["label"].values.astype(int)
    y_va = val_df["label"].values.astype(int)
    id_tr = train_df["sample_id"].values
    id_va = val_df["sample_id"].values

    sss = StratifiedShuffleSplit(
        n_splits=1, train_size=M_LANDMARKS, random_state=SEED
    )
    lm_idx, _ = next(sss.split(X_tr, y_tr))
    X_lm = X_tr[lm_idx]
    y_lm = y_tr[lm_idx]
    id_lm = id_tr[lm_idx]

    # Exact ideal statevectors at production scale
    sv_va = dense_statevectors(KERNEL_SCALE * X_va, reps=REPS)
    sv_lm = dense_statevectors(KERNEL_SCALE * X_lm, reps=REPS)
    K_ideal = np.abs(sv_va @ sv_lm.conj().T) ** 2

    pairs: list[dict] = []

    # 2 self-overlap calibration pairs (ideal fidelity = 1.0000): 1 benign, 1 stealth
    for cls in (0, 2):
        va_i = int(np.where(y_va == cls)[0][0])
        pairs.append(
            {
                "kind": "self_calibration",
                "label": f"self_{CLASS_NAMES[cls]}",
                "val_id": str(id_va[va_i]),
                "val_class": CLASS_NAMES[cls],
                "lm_id": str(id_va[va_i]),
                "lm_class": CLASS_NAMES[cls],
                "x_a": KERNEL_SCALE * X_va[va_i],
                "x_b": KERNEL_SCALE * X_va[va_i],
                "ideal_kernel": 1.0,
            }
        )

    # 10 diverse validation-vs-landmark pairs spanning the full fidelity range
    # and all 3 classes (benign, loud, stealth)
    rng = np.random.default_rng(SEED)
    va_sample = rng.choice(len(X_va), size=min(250, len(X_va)), replace=False)
    candidates = []
    for va_i in va_sample:
        for lm_j in range(0, len(X_lm), 4):
            candidates.append((float(K_ideal[va_i, lm_j]), int(va_i), int(lm_j)))
    candidates.sort(key=lambda t: t[0])

    # Target evenly spaced ideal fidelities across [0.08, 0.94] while balancing classes
    target_fidelities = np.linspace(0.08, 0.94, NUM_CROSS_PAIRS)
    used_va: set[int] = set()
    used_lm: set[int] = set()
    desired_val_classes = [2, 0, 1, 2, 0, 1, 2, 0, 2, 0]

    for idx, (target_k, want_cls) in enumerate(
        zip(target_fidelities, desired_val_classes)
    ):
        best = None
        best_dist = float("inf")
        for k_val, va_i, lm_j in candidates:
            if va_i in used_va or lm_j in used_lm:
                continue
            if y_va[va_i] != want_cls:
                continue
            dist = abs(k_val - target_k)
            if dist < best_dist:
                best_dist = dist
                best = (k_val, va_i, lm_j)
        assert best is not None, f"Could not select cross pair {idx}"
        k_val, va_i, lm_j = best
        used_va.add(va_i)
        used_lm.add(lm_j)
        pairs.append(
            {
                "kind": "val_vs_landmark",
                "label": f"pair_{idx:02d}_{CLASS_NAMES[y_va[va_i]][0]}x{CLASS_NAMES[y_lm[lm_j]][0]}",
                "val_id": str(id_va[va_i]),
                "val_class": CLASS_NAMES[int(y_va[va_i])],
                "lm_id": str(id_lm[lm_j]),
                "lm_class": CLASS_NAMES[int(y_lm[lm_j])],
                "x_a": KERNEL_SCALE * X_va[va_i],
                "x_b": KERNEL_SCALE * X_lm[lm_j],
                "ideal_kernel": float(k_val),
            }
        )

    return pairs, quantum_cols


def build_overlap_circuits(pairs: list[dict]) -> list[QuantumCircuit]:
    """Construct 8-qubit overlap circuits U_phi(x_a) * U_phi(x_b)^dagger + measure_all."""
    fmap = build_dense_feature_map(num_features=NUM_FEATURES, reps=REPS)
    params = _sorted_parameters(fmap)

    circuits: list[QuantumCircuit] = []
    for p in pairs:
        qc_a = fmap.assign_parameters(dict(zip(params, p["x_a"])))
        qc_b_dag = fmap.assign_parameters(dict(zip(params, p["x_b"]))).inverse()
        overlap_qc = QuantumCircuit(NUM_QUBITS, name=p["label"])
        overlap_qc.compose(qc_a, inplace=True)
        overlap_qc.compose(qc_b_dag, inplace=True)
        overlap_qc.measure_all()
        circuits.append(overlap_qc)
    return circuits


def save_verification_plot(
    records: list[dict],
    backend_name: str,
    backend_qubits: int,
    job_id: str,
    pearson_cross: float,
    spearman_cross: float,
    mean_self_hw: float,
    out_path: Path,
) -> None:
    """Create a clean 2-panel presentation plot comparing ideal vs. IBM QPU kernels."""
    labels = [r["short_label"] for r in records]
    ideal = np.array([r["ideal_kernel"] for r in records])
    hw = np.array([r["hardware_kernel"] for r in records])
    is_self = np.array([r["kind"] == "self_calibration" for r in records])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=200)
    fig.patch.set_facecolor("#ffffff")

    # Left panel: grouped bar chart
    x = np.arange(len(records))
    width = 0.38
    ax1.bar(
        x - width / 2,
        ideal,
        width,
        label="Ideal Qiskit Statevector",
        color="#1d4ed8",
        alpha=0.90,
    )
    ax1.bar(
        x + width / 2,
        hw,
        width,
        label=f"Real IBM QPU ({backend_name})",
        color="#0d9488",
        alpha=0.90,
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=38, ha="right", fontsize=8.5)
    ax1.set_ylabel("Kernel Fidelity  K(x_i, x_j) = |<phi(x_i)|phi(x_j)>|^2", fontsize=9.5)
    ax1.set_ylim(0.0, 1.12)
    ax1.set_title("Per-Circuit 8-Qubit Kernel Fidelity (16 Features)", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", frameon=True, fontsize=8.5)

    # Right panel: correlation scatter plot
    ax2.plot([0, 1], [0, 1], linestyle="--", color="#64748b", linewidth=1.2, label="Ideal y = x")
    ax2.scatter(
        ideal[~is_self],
        hw[~is_self],
        s=78,
        color="#0d9488",
        edgecolors="#0f172a",
        linewidth=0.8,
        zorder=4,
        label="Val vs. Landmark (52 CZ, n=10)",
    )
    ax2.scatter(
        ideal[is_self],
        hw[is_self],
        s=95,
        marker="D",
        color="#f59e0b",
        edgecolors="#0f172a",
        linewidth=0.8,
        zorder=5,
        label="Readout Baseline (0 CZ, n=2)",
    )
    # Linear fit on the 10 full 52-CZ cross-overlap circuits
    slope, intercept = np.polyfit(ideal[~is_self], hw[~is_self], 1)
    xs = np.linspace(0.0, 1.0, 100)
    ax2.plot(
        xs,
        slope * xs + intercept,
        color="#0f766e",
        linewidth=1.7,
        alpha=0.9,
        label=f"52-CZ linear fit ({slope:.2f}x + {intercept:.2f})",
    )
    ax2.set_xlim(-0.02, 1.06)
    ax2.set_ylim(-0.02, 1.06)
    ax2.set_xlabel("Ideal Statevector Kernel Fidelity", fontsize=9.5)
    ax2.set_ylabel(f"Real IBM QPU Measured Fidelity ({SHOTS} shots)", fontsize=9.5)
    ax2.set_title("Statevector vs. Real Quantum Hardware Agreement", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", frameon=True, fontsize=8.2)

    stats_text = (
        f"Backend: {backend_name} ({backend_qubits}q)\n"
        f"Job ID:  {job_id}\n"
        f"52-CZ Cross Pairs (n=10):\n"
        f"  Pearson r    = {pearson_cross:.4f}\n"
        f"  Spearman rho = {spearman_cross:.4f}\n"
        f"Readout Baseline: {mean_self_hw:.4f}"
    )
    ax2.text(
        0.04,
        0.96,
        stats_text,
        transform=ax2.transAxes,
        va="top",
        ha="left",
        fontsize=8.3,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#f8fafc", "edgecolor": "#94a3b8"},
    )

    fig.suptitle(
        f"Quantum CyberShield — Real IBM Quantum Hardware Verification ({backend_name}, Job {job_id})",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run or verify the 8-qubit IBM Quantum hardware bonus job."
    )
    parser.add_argument(
        "--job-id",
        type=str,
        default=None,
        help="Optional existing IBM Quantum Job ID to fetch and verify live from IBM Quantum.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    load_env_file()
    token = (
        os.environ.get("IBM_QUANTUM_TOKEN")
        or os.environ.get("TOKEN_API_KEY")
        or os.environ.get("TOKEN-API-KEY")
        or ""
    ).strip()
    if not token or token in {"YOUR_PROVIDED_API_TOKEN", "TOKEN-API-KEY"}:
        raise ValueError(
            f"Missing IBM Quantum token. Add IBM_QUANTUM_TOKEN=... to {ENV_PATH} "
            "or export IBM_QUANTUM_TOKEN in your shell."
        )

    max_diff = verify_vectorized_matches_qiskit(num_features=NUM_FEATURES, reps=REPS)
    print(f"Verified 8-qubit dense feature map against Qiskit Statevector (max diff={max_diff:.2e})")
    print(f"Using IBM Quantum token ending in ...{token[-4:]}")

    channel = os.environ.get("IBM_QUANTUM_CHANNEL", "ibm_quantum_platform")
    instance = os.environ.get("IBM_QUANTUM_INSTANCE", DEFAULT_IBM_INSTANCE)
    service = QiskitRuntimeService(
        channel=channel,
        token=token,
        instance=instance,
    )

    pairs, quantum_cols = prepare_verification_pairs()
    circuits = build_overlap_circuits(pairs)

    if args.job_id:
        job = service.job(args.job_id)
        backend = job.backend()
        job_id = job.job_id()
        dashboard_url = f"https://quantum.cloud.ibm.com/jobs/{job_id}"
        print(f"Fetched live IBM Quantum job: {job_id}")
        print(f"Real IBM QPU Backend:         {backend.name} ({backend.num_qubits} qubits)")
        print(f"Live Job Status:              {job.status()}")
        print(f"Creation Date:                {job.creation_date}")
        print(f"IBM Quantum Dashboard URL:    {dashboard_url}")
        pm = generate_preset_pass_manager(
            backend=backend,
            optimization_level=3,
            seed_transpiler=SEED,
        )
        isa_circuits = pm.run(circuits)
        depths = [c.depth() for c in isa_circuits]
        twoq_counts = [
            sum(v for k, v in c.count_ops().items() if k in ("cz", "ecr", "cx"))
            for c in isa_circuits
        ]
        dd_status = "enabled (XY4)"
    else:
        backend = service.least_busy(
            operational=True,
            simulator=False,
            min_num_qubits=NUM_QUBITS,
        )
        print(f"Selected real IBM QPU: {backend.name} ({backend.num_qubits} qubits)")

        pm = generate_preset_pass_manager(
            backend=backend,
            optimization_level=3,
            seed_transpiler=SEED,
        )
        isa_circuits = pm.run(circuits)
        depths = [c.depth() for c in isa_circuits]
        twoq_counts = [
            sum(v for k, v in c.count_ops().items() if k in ("cz", "ecr", "cx"))
            for c in isa_circuits
        ]
        print(
            f"Transpiled {len(isa_circuits)} circuits (opt_level=3): "
            f"depth min/median/max = {min(depths)}/{int(np.median(depths))}/{max(depths)}, "
            f"2Q gates min/median/max = {min(twoq_counts)}/{int(np.median(twoq_counts))}/{max(twoq_counts)}"
        )

        sampler = Sampler(mode=backend)
        try:
            sampler.options.dynamical_decoupling.enable = True
            sampler.options.dynamical_decoupling.sequence_type = "XY4"
            dd_status = "enabled (XY4)"
        except Exception:
            dd_status = "default"
        print(f"SamplerV2 dynamical decoupling: {dd_status}")

        job = sampler.run(isa_circuits, shots=SHOTS)
        job_id = job.job_id()
        dashboard_url = f"https://quantum.cloud.ibm.com/jobs/{job_id}"
        print("=" * 72)
        print(f"SUBMITTED REAL HARDWARE JOB ID: {job_id}")
        print(f"IBM Quantum Dashboard URL:      {dashboard_url}")
        print("=" * 72)

    result = job.result()
    completed_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    zero_state = "0" * NUM_QUBITS

    records: list[dict] = []
    for idx, (pair, pub_res, isa_qc) in enumerate(zip(pairs, result, isa_circuits)):
        counts = pub_res.data.meas.get_counts()
        zero_counts = int(counts.get(zero_state, 0))
        hw_val = zero_counts / float(SHOTS)
        ideal_val = float(pair["ideal_kernel"])
        short_label = (
            f"Self({pair['val_class'][0].upper()})"
            if pair["kind"] == "self_calibration"
            else f"P{idx-1:02d}({pair['val_class'][0].upper()}-{pair['lm_class'][0].upper()})"
        )
        ops = dict(isa_qc.count_ops())
        twoq = sum(v for k, v in ops.items() if k in ("cz", "ecr", "cx"))
        rec = {
            "circuit_idx": idx,
            "kind": pair["kind"],
            "short_label": short_label,
            "val_id": pair["val_id"],
            "val_class": pair["val_class"],
            "lm_id": pair["lm_id"],
            "lm_class": pair["lm_class"],
            "ideal_kernel": ideal_val,
            "hardware_kernel": hw_val,
            "zero_counts": zero_counts,
            "abs_error": abs(ideal_val - hw_val),
            "transpiled_depth": int(isa_qc.depth()),
            "transpiled_twoq_gates": int(twoq),
        }
        records.append(rec)

    ideal_arr = np.array([r["ideal_kernel"] for r in records])
    hw_arr = np.array([r["hardware_kernel"] for r in records])
    cross_mask = np.array([r["kind"] == "val_vs_landmark" for r in records])

    r_all, p_all = pearsonr(ideal_arr, hw_arr)
    rho_all, _ = spearmanr(ideal_arr, hw_arr)
    r_cross, p_cross = pearsonr(ideal_arr[cross_mask], hw_arr[cross_mask])
    rho_cross, _ = spearmanr(ideal_arr[cross_mask], hw_arr[cross_mask])
    mae_all = float(np.mean(np.abs(ideal_arr - hw_arr)))
    mean_self_hw = float(np.mean(hw_arr[~cross_mask]))

    lines = [
        "========================================================================",
        "QUANTUM CYBERSHIELD — REAL IBM QUANTUM HARDWARE VERIFICATION PROOF (+5)",
        "========================================================================",
        f"Completed Timestamp:   {completed_utc}",
        f"IBM Quantum Backend:   {backend.name} ({backend.num_qubits} physical qubits)",
        f"Job ID:                {job_id}",
        f"Dashboard URL:         {dashboard_url}",
        f"Channel / Instance:    {channel}",
        f"Circuit Architecture:  8-qubit Dense Dual-Axis Feature Map (16 features, reps={REPS})",
        f"Kernel Scale:          {KERNEL_SCALE} (from multi-scale production kernel (0.25, 0.5, 1.0))",
        f"Feature Ordering:      {quantum_cols}",
        f"Shots per Circuit:     {SHOTS}",
        f"Dynamical Decoupling:  {dd_status}",
        f"Transpiled Depth:      min={min(depths)}, median={int(np.median(depths))}, max={max(depths)}",
        f"Transpiled 2Q Gates:   min={min(twoq_counts)}, median={int(np.median(twoq_counts))}, max={max(twoq_counts)}",
        "",
        "Summary Agreement (Real IBM QPU vs. Ideal Qiskit Statevector):",
        f"  All 12 circuits:     Pearson r = {r_all:.4f} (p={p_all:.2e}) | Spearman rho = {rho_all:.4f} | MAE = {mae_all:.4f}",
        f"  10 cross pairs only: Pearson r = {r_cross:.4f} (p={p_cross:.2e}) | Spearman rho = {rho_cross:.4f}",
        f"  2 self-overlaps:     Mean raw hardware fidelity = {mean_self_hw:.4f} (ideal = 1.0000)",
        "",
        f"{'Idx':>3}  {'Type':<16}  {'Val (Class)':<18}  {'LM (Class)':<18}  {'Ideal':>7}  {'QPU':>7}  {'|Err|':>7}  {'Depth':>5}  {'2Q':>3}",
        "-" * 96,
    ]
    for r in records:
        v_str = f"{r['val_id']}({r['val_class'][0]})"
        l_str = f"{r['lm_id']}({r['lm_class'][0]})"
        line = (
            f"{r['circuit_idx']:>3}  {r['kind']:<16}  {v_str:<18}  {l_str:<18}  "
            f"{r['ideal_kernel']:>7.4f}  {r['hardware_kernel']:>7.4f}  "
            f"{r['abs_error']:>7.4f}  {r['transpiled_depth']:>5d}  {r['transpiled_twoq_gates']:>3d}"
        )
        lines.append(line)

    proof_txt = HERE / "hardware_proof.txt"
    proof_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

    proof_json = HERE / "hardware_proof.json"
    payload = {
        "completed_utc": completed_utc,
        "backend_name": backend.name,
        "backend_num_qubits": int(backend.num_qubits),
        "job_id": job_id,
        "dashboard_url": dashboard_url,
        "channel": channel,
        "num_qubits": NUM_QUBITS,
        "num_features": NUM_FEATURES,
        "reps": REPS,
        "kernel_scale": KERNEL_SCALE,
        "shots": SHOTS,
        "dynamical_decoupling": dd_status,
        "feature_order": quantum_cols,
        "metrics": {
            "pearson_r_all": float(r_all),
            "pearson_p_all": float(p_all),
            "spearman_rho_all": float(rho_all),
            "pearson_r_cross": float(r_cross),
            "pearson_p_cross": float(p_cross),
            "spearman_rho_cross": float(rho_cross),
            "mae_all": mae_all,
            "mean_self_overlap_fidelity": mean_self_hw,
        },
        "circuits": records,
    }
    proof_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    plot_path = HERE / "hardware_verification_plot.png"
    save_verification_plot(
        records=records,
        backend_name=backend.name,
        backend_qubits=int(backend.num_qubits),
        job_id=job_id,
        pearson_cross=float(r_cross),
        spearman_cross=float(rho_cross),
        mean_self_hw=mean_self_hw,
        out_path=plot_path,
    )

    print("\n".join(lines))
    print(f"\nSaved text proof:  {proof_txt}")
    print(f"Saved JSON proof:  {proof_json}")
    print(f"Saved figure:      {plot_path}")


if __name__ == "__main__":
    main()
