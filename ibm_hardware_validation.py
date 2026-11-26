"""Full 1,000-Row Validation Dataset Execution on Real IBM Quantum Hardware.

Executes the exact 8-qubit, 16-feature dual-axis dense quantum kernel overlap
circuit U_phi(x_lm)^dagger * U_phi(x_val) across ALL 1,000 rows of
data/validation.csv against 12 stratified training landmarks (= 12,000 real
8-qubit quantum kernel overlaps + 288 train-only calibration overlaps) on a
real IBM Quantum QPU via SamplerV2 parameterized PUBs and 6-way parallel
spatial packing on isolated 8-qubit chains.

Feeds the REAL IBM QPU-measured kernel matrix directly into the trained model
(trained strictly on data/train.csv with zero validation leakage) and reports
complete per-label metrics (0_benign, 1_loud, 2_stealth):
  - Precision, Recall, F1-score, Support, Per-class Accuracy
  - 3x3 Confusion Matrix
  - Exact 70-point Quantum CyberShield competition score breakdown
for both:
  1. Pure Real-QPU Quantum Kernel Classifier (100% IBM QPU features)
  2. Hybrid Real-QPU + Classical Ensemble (35% IBM QPU QK + 45% HGB + 20% ET)

Usage:
    python ibm_hardware_validation.py --dry-run   # local ISA + fidelity check only
    python ibm_hardware_validation.py             # submit and run on real IBM QPU
    python ibm_hardware_validation.py --job-id ID # fetch and analyze existing job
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
from qiskit import ClassicalRegister, QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit.transpiler import CouplingMap
from qiskit_ibm_runtime import QiskitRuntimeService
from qiskit_ibm_runtime import SamplerV2 as Sampler
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import MinMaxScaler, RobustScaler

from ibm_hardware_bonus import DEFAULT_IBM_INSTANCE, load_env_file
from quantum_kernel import (
    _sorted_parameters,
    build_dense_feature_map,
    dense_quantum_kernel_matrix,
    verify_vectorized_matches_qiskit,
)
from train_qiskit_kernel import (
    STEALTH_FIRST_ORDER,
    add_interaction_features,
    competition_score,
    predict_with_weights,
    search_best_weights_cv,
    to_log_frame,
)

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"

SEED = 42
NUM_FEATURES = 16
NUM_QUBITS = 8
REPS = 1
KERNEL_SCALE = 0.5
M_LANDMARKS = 12
PATCHES_PER_PUB = 6
N_CAL_TRAIN = 24
SHOTS = 512
N_FOLDS_CLASSICAL = 10

CLASS_NAMES = ["0_benign", "1_loud", "2_stealth"]


def select_isolated_chains(backend, num_patches: int = PATCHES_PER_PUB) -> list[dict]:
    """Select the lowest-error spatially isolated 8-qubit chains with 1-hop idle buffers."""
    target = backend.target
    cm = backend.coupling_map
    adj: dict[int, set[int]] = {q: set() for q in range(backend.num_qubits)}
    for u, v in cm.get_edges():
        adj[u].add(v)
        adj[v].add(u)

    twoq_gate = next(g for g in ("cz", "ecr", "cx") if g in target.operation_names)

    def edge_err(u: int, v: int) -> float:
        for pair in ((u, v), (v, u)):
            props = target[twoq_gate].get(pair)
            if props and props.error is not None:
                return float(props.error)
        return 0.05

    def ro_err(q: int) -> float:
        props = target["measure"].get((q,))
        return float(props.error) if (props and props.error is not None) else 0.05

    cand_paths: list[tuple[float, list[int]]] = []
    for start in range(backend.num_qubits):
        path = [start]
        while len(path) < NUM_QUBITS:
            cur = path[-1]
            nbs = [nb for nb in adj[cur] if nb not in path]
            if not nbs:
                break
            nbs.sort(key=lambda nb: edge_err(cur, nb) + ro_err(nb))
            path.append(nbs[0])
        if len(path) == NUM_QUBITS:
            score = sum(edge_err(path[i], path[i + 1]) for i in range(NUM_QUBITS - 1)) + sum(
                ro_err(q) for q in path
            )
            cand_paths.append((score, path))

    cand_paths.sort(key=lambda t: t[0])
    selected: list[dict] = []
    blocked: set[int] = set()
    for score, path in cand_paths:
        if any(q in blocked for q in path):
            continue
        selected.append(
            {
                "qubits": path,
                "mean_twoq_err": float(
                    np.mean([edge_err(path[i], path[i + 1]) for i in range(NUM_QUBITS - 1)])
                ),
                "mean_ro_err": float(np.mean([ro_err(q) for q in path])),
                "score": float(score),
            }
        )
        for q in path:
            blocked.add(q)
            blocked.update(adj[q])
        if len(selected) == num_patches:
            break

    if len(selected) < num_patches:
        raise RuntimeError(
            f"Only found {len(selected)} isolated 8-qubit chains on {backend.name}; "
            f"needed {num_patches}."
        )
    return selected


def build_packed_isa_pub_circuits(
    backend,
    patches: list[dict],
    X_landmarks_scaled: np.ndarray,
    verify_sample_scaled: np.ndarray,
) -> tuple[list[QuantumCircuit], list[dict]]:
    """Build 2 packed 156-qubit ISA circuits (6 landmarks each) verified against backend.target."""
    target = backend.target
    basis_gates = [g for g in ("cz", "ecr", "cx", "id", "rz", "sx", "x") if g in target.operation_names]
    chain_cm = CouplingMap.from_line(NUM_QUBITS, bidirectional=True)

    fmap = build_dense_feature_map(num_features=NUM_FEATURES, reps=REPS)
    fmap_params = _sorted_parameters(fmap)

    pub_circuits: list[QuantumCircuit] = []
    patch_meta: list[dict] = []

    num_pubs = M_LANDMARKS // PATCHES_PER_PUB
    assert M_LANDMARKS == num_pubs * PATCHES_PER_PUB

    for pub_idx in range(num_pubs):
        packed = QuantumCircuit(backend.num_qubits, name=f"val_qkernel_pub{pub_idx}")
        for slot in range(PATCHES_PER_PUB):
            lm_idx = pub_idx * PATCHES_PER_PUB + slot
            x_lm = X_landmarks_scaled[lm_idx]
            phys_qubits = patches[slot]["qubits"]

            ov = QuantumCircuit(NUM_QUBITS)
            ov.compose(fmap, inplace=True)
            ov.compose(
                fmap.assign_parameters(dict(zip(fmap_params, x_lm))).inverse(),
                inplace=True,
            )
            isa_8q = transpile(
                ov,
                basis_gates=basis_gates,
                coupling_map=chain_cm,
                optimization_level=3,
                seed_transpiler=SEED + lm_idx,
            )

            # Exact statevector self-check before adding measurements
            bound_8q = isa_8q.assign_parameters(
                dict(zip(_sorted_parameters(isa_8q), verify_sample_scaled))
            )
            p0_isa = float(abs(Statevector.from_instruction(bound_8q).data[0]) ** 2)
            p0_ideal = float(
                dense_quantum_kernel_matrix(
                    verify_sample_scaled[None, :] / KERNEL_SCALE,
                    x_lm[None, :] / KERNEL_SCALE,
                    reps=REPS,
                    scales=(KERNEL_SCALE,),
                )[0, 0]
            )
            diff = abs(p0_isa - p0_ideal)
            assert diff < 1e-12, f"Transpiled patch {lm_idx} fidelity mismatch: {diff}"

            # Map local qubits 0..7 onto physical chain qubits on the full backend circuit
            creg = ClassicalRegister(NUM_QUBITS, name=f"lm_{slot}")
            packed.add_register(creg)

            for inst in isa_8q.data:
                local_qargs = [isa_8q.find_bit(q).index for q in inst.qubits]
                phys_qargs = [phys_qubits[i] for i in local_qargs]
                # Validate native hardware support on exact physical qubits
                if inst.operation.name == "cz" and not target.instruction_supported("cz", phys_qargs):
                    phys_qargs = list(reversed(phys_qargs))
                assert target.instruction_supported(inst.operation.name, phys_qargs), (
                    f"Unsupported op {inst.operation.name} on physical qubits {phys_qargs}"
                )
                packed.append(inst.operation, phys_qargs, [])

            for local_i, phys_q in enumerate(phys_qubits):
                assert target.instruction_supported("measure", [phys_q])
                packed.measure(phys_q, creg[local_i])

            ops = dict(isa_8q.count_ops())
            twoq = sum(v for k, v in ops.items() if k in ("cz", "ecr", "cx"))
            patch_meta.append(
                {
                    "landmark_idx": lm_idx,
                    "pub_idx": pub_idx,
                    "slot": slot,
                    "physical_qubits": phys_qubits,
                    "transpiled_depth": int(isa_8q.depth()),
                    "transpiled_twoq_gates": int(twoq),
                    "mean_twoq_err": patches[slot]["mean_twoq_err"],
                    "mean_ro_err": patches[slot]["mean_ro_err"],
                    "exact_sv_diff": diff,
                }
            )

        assert packed.num_parameters == NUM_FEATURES, (
            f"Expected {NUM_FEATURES} shared parameters, got {packed.num_parameters}"
        )
        pub_circuits.append(packed)

    return pub_circuits, patch_meta


def align_param_matrix(circuit: QuantumCircuit, X_scaled: np.ndarray) -> np.ndarray:
    """Order columns of X_scaled to match list(circuit.parameters) exactly."""
    col_indices = [int(p.index) for p in circuit.parameters]
    return np.ascontiguousarray(X_scaled[:, col_indices], dtype=np.float64)


def extract_zero_probabilities(pub_result, num_bindings: int, shots: int) -> np.ndarray:
    """Extract P(00000000) for all bindings across the 6 ClassicalRegisters of one PUB."""
    out = np.zeros((num_bindings, PATCHES_PER_PUB), dtype=np.float64)
    zero_str = "0" * NUM_QUBITS
    for slot in range(PATCHES_PER_PUB):
        bit_arr = getattr(pub_result.data, f"lm_{slot}")
        # bit_arr.array has shape (num_bindings, shots, num_bytes); all-zero iff every byte == 0
        zero_counts_vec = np.sum(np.all(bit_arr.array == 0, axis=-1), axis=-1)
        # Cross-check index 0 against get_counts(0) to guarantee bit-packing consistency
        counts_0 = bit_arr.get_counts(0)
        assert int(zero_counts_vec[0]) == int(counts_0.get(zero_str, 0)), (
            f"BitArray zero-count mismatch on slot {slot}: "
            f"{zero_counts_vec[0]} vs {counts_0.get(zero_str, 0)}"
        )
        out[:, slot] = zero_counts_vec / float(shots)
    return out


def compute_detailed_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute per-label Precision/Recall/F1/Support, per-class accuracy, CM, and /70 score."""
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    comp = competition_score(y_true, y_pred)
    overall_acc = float(accuracy_score(y_true, y_pred))

    per_label = {}
    for idx, cname in enumerate(CLASS_NAMES):
        per_label[cname] = {
            "precision": float(prec[idx]),
            "recall": float(rec[idx]),
            "f1": float(f1[idx]),
            "support": int(sup[idx]),
            "correct": int(cm[idx, idx]),
        }

    return {
        "overall_accuracy": overall_acc,
        "competition_score": comp,
        "per_label": per_label,
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=[0, 1, 2], target_names=CLASS_NAMES, digits=4, zero_division=0
        ),
    }


def format_metrics_block(title: str, metrics: dict) -> list[str]:
    """Format a clean human-readable per-label metrics section."""
    comp = metrics["competition_score"]
    cm = metrics["confusion_matrix"]
    lines = [
        f"--- {title} ---",
        f"Overall Accuracy:     {metrics['overall_accuracy']:.4f} ({int(round(metrics['overall_accuracy']*1000))}/1000)",
        f"Competition Score:    {comp['total_70']:.2f} / 70.00",
        f"  Macro-F1:           {comp['macro_f1']:.4f}  ({25.0 * comp['macro_f1']:.2f} / 25 pts)",
        f"  Stealth-F1:         {comp['stealth_f1']:.4f}  ({10.0 * comp['stealth_f1']:.2f} / 10 pts)",
        f"  Stealth Precision:  {comp['stealth_prec']:.4f}  ({10.0 * comp['stealth_prec']:.2f} / 10 pts)",
        f"  Stealth Recall:     {comp['stealth_recall']:.4f} | Benign-Not-Attack: {comp['benign_not_attack']:.4f}",
        "",
        f"  {'Label':<12} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Correct / Support':>18}",
        "  " + "-" * 64,
    ]
    for cname in CLASS_NAMES:
        pl = metrics["per_label"][cname]
        lines.append(
            f"  {cname:<12} {pl['precision']:>10.4f} {pl['recall']:>10.4f} "
            f"{pl['f1']:>10.4f} {pl['correct']:>8d} / {pl['support']:<7d}"
        )
    lines.append("")
    lines.append("  Confusion Matrix (rows = True, cols = Predicted):")
    lines.append(f"  {'':<12} {'Pred 0_ben':>10} {'Pred 1_lou':>10} {'Pred 2_ste':>10}")
    for i, cname in enumerate(CLASS_NAMES):
        lines.append(f"  {cname:<12} {cm[i][0]:>10d} {cm[i][1]:>10d} {cm[i][2]:>10d}")
    lines.append("")
    return lines


def save_validation_plot(
    K_va_ideal: np.ndarray,
    K_va_qpu_cal: np.ndarray,
    r_all: float,
    rho_all: float,
    metrics_pure_qpu: dict,
    metrics_pure_ideal: dict,
    metrics_hybrid_qpu: dict,
    metrics_hybrid_ideal: dict,
    backend_name: str,
    job_id: str,
    out_path: Path,
) -> None:
    """Create a 3-panel presentation figure for full 1,000-row real IBM QPU validation."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=200)
    fig.patch.set_facecolor("#ffffff")

    # Panel 1: 12,000 real IBM QPU overlaps vs Ideal Statevector
    ax = axes[0]
    rng = np.random.default_rng(SEED)
    flat_id = K_va_ideal.ravel()
    flat_hw = K_va_qpu_cal.ravel()
    sub = rng.choice(len(flat_id), size=min(3000, len(flat_id)), replace=False)
    ax.scatter(flat_id[sub], flat_hw[sub], s=8, alpha=0.28, color="#0d9488", edgecolors="none")
    ax.plot([0, 1], [0, 1], "--", color="#334155", linewidth=1.3, label="Ideal y = x")
    ax.set_xlim(-0.02, 1.04)
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel("Ideal Qiskit Statevector Kernel", fontsize=9.5)
    ax.set_ylabel(f"Real IBM QPU Kernel ({backend_name}, calibrated)", fontsize=9.5)
    ax.set_title("12,000 Validation Overlaps (All 1,000 Rows)", fontsize=10.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.text(
        0.04,
        0.95,
        f"N = 12,000 overlaps\nPearson r = {r_all:.4f}\nSpearman rho = {rho_all:.4f}\nShots = {SHOTS}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.5,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f8fafc", "edgecolor": "#94a3b8"},
    )

    # Panel 2: Per-label F1 comparison across models
    ax = axes[1]
    x = np.arange(3)
    w = 0.20
    f1_pure_id = [metrics_pure_ideal["per_label"][c]["f1"] for c in CLASS_NAMES]
    f1_pure_hw = [metrics_pure_qpu["per_label"][c]["f1"] for c in CLASS_NAMES]
    f1_hyb_id = [metrics_hybrid_ideal["per_label"][c]["f1"] for c in CLASS_NAMES]
    f1_hyb_hw = [metrics_hybrid_qpu["per_label"][c]["f1"] for c in CLASS_NAMES]

    ax.bar(x - 1.5 * w, f1_pure_id, w, label="Pure QK (Ideal)", color="#93c5fd")
    ax.bar(x - 0.5 * w, f1_pure_hw, w, label="Pure QK (Real QPU)", color="#2563eb")
    ax.bar(x + 0.5 * w, f1_hyb_id, w, label="Hybrid (Ideal)", color="#5eead4")
    ax.bar(x + 1.5 * w, f1_hyb_hw, w, label="Hybrid (Real QPU)", color="#0f766e")

    ax.set_xticks(x)
    ax.set_xticklabels(["Benign (621)", "Loud (209)", "Stealth (170)"], fontsize=9.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("F1-Score (Full 1,000 Validation Rows)", fontsize=9.5)
    ax.set_title("Per-Label F1: Real IBM QPU vs. Ideal", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    # Panel 3: Hybrid Real-QPU Confusion Matrix (normalized by true class)
    ax = axes[2]
    cm = np.array(metrics_hybrid_qpu["confusion_matrix"], dtype=np.float64)
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(cm_norm, cmap="Teal" if "Teal" in plt.colormaps() else "Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(["Benign", "Loud", "Stealth"], fontsize=9)
    ax.set_yticklabels(["Benign", "Loud", "Stealth"], fontsize=9)
    ax.set_xlabel("Predicted Label", fontsize=9.5)
    ax.set_ylabel("True Label", fontsize=9.5)
    ax.set_title(
        f"Hybrid Real-QPU Confusion Matrix\n(Score: {metrics_hybrid_qpu['competition_score']['total_70']:.2f}/70)",
        fontsize=10.5,
        fontweight="bold",
    )
    for i in range(3):
        for j in range(3):
            txt_color = "white" if cm_norm[i, j] > 0.55 else "#0f172a"
            ax.text(
                j,
                i,
                f"{int(cm[i, j])}\n({cm_norm[i, j]*100:.1f}%)",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=9,
                fontweight="bold",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        f"Quantum CyberShield — Full 1,000-Row Validation on Real IBM Quantum Hardware ({backend_name}, Job {job_id})",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ALL 1,000 validation.csv rows through the trained model on real IBM QPU."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate ISA circuits, exact statevectors, and local training without submitting to IBM.",
    )
    parser.add_argument(
        "--job-id",
        type=str,
        default=None,
        help="Fetch results from an already-submitted IBM Quantum Job ID.",
    )
    parser.add_argument(
        "--shots",
        type=int,
        default=SHOTS,
        help=f"Shots per circuit binding (default: {SHOTS}).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    shots = int(args.shots)

    load_env_file()
    token = (
        os.environ.get("IBM_QUANTUM_TOKEN")
        or os.environ.get("TOKEN_API_KEY")
        or os.environ.get("TOKEN-API-KEY")
        or ""
    ).strip()
    if not token or token in {"YOUR_PROVIDED_API_TOKEN", "TOKEN-API-KEY"}:
        raise ValueError("Missing IBM_QUANTUM_TOKEN in .env or environment.")

    max_diff = verify_vectorized_matches_qiskit(num_features=NUM_FEATURES, reps=REPS)
    print(f"Verified 8-qubit dense feature map against Qiskit Statevector (max diff={max_diff:.2e})")

    # 1. Load train.csv and untouched validation.csv
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "validation.csv")
    feature_cols = sorted([c for c in train_df.columns if c not in ("sample_id", "label")])
    quantum_cols = [c for c in STEALTH_FIRST_ORDER if c in feature_cols]

    tr_log = to_log_frame(train_df, feature_cols)
    va_log = to_log_frame(val_df, feature_cols)
    y_train = train_df["label"].values.astype(int)
    y_val = val_df["label"].values.astype(int)

    # Fit quantum preprocessing strictly on train.csv
    robust = RobustScaler()
    angle_scaler = MinMaxScaler(feature_range=(0.0, np.pi))
    X_tr_q = angle_scaler.fit_transform(
        np.clip(robust.fit_transform(tr_log[quantum_cols].values), -5.0, 5.0)
    )
    X_va_q = angle_scaler.transform(
        np.clip(robust.transform(va_log[quantum_cols].values), -5.0, 5.0)
    )

    # Select 12 stratified landmarks strictly from train.csv
    sss_lm = StratifiedShuffleSplit(n_splits=1, train_size=M_LANDMARKS, random_state=SEED)
    lm_idx, non_lm_idx = next(sss_lm.split(X_tr_q, y_train))
    X_lm = X_tr_q[lm_idx]
    y_lm = y_train[lm_idx]
    id_lm = train_df["sample_id"].values[lm_idx]

    # Select 24 train-only calibration samples (disjoint from landmarks, ZERO validation leakage)
    sss_cal = StratifiedShuffleSplit(n_splits=1, train_size=N_CAL_TRAIN, random_state=SEED + 100)
    cal_sub_idx, _ = next(sss_cal.split(X_tr_q[non_lm_idx], y_train[non_lm_idx]))
    cal_idx = non_lm_idx[cal_sub_idx]
    X_cal = X_tr_q[cal_idx]

    # Compute ideal training, calibration, and validation kernel matrices
    K_tr_ideal = dense_quantum_kernel_matrix(X_tr_q, X_lm, reps=REPS, scales=(KERNEL_SCALE,))
    K_cal_ideal = dense_quantum_kernel_matrix(X_cal, X_lm, reps=REPS, scales=(KERNEL_SCALE,))
    K_va_ideal = dense_quantum_kernel_matrix(X_va_q, X_lm, reps=REPS, scales=(KERNEL_SCALE,))

    # Train Pure Quantum Kernel LogisticRegression strictly on train.csv
    lr_full = LogisticRegression(
        C=1.0, class_weight="balanced", max_iter=3000, random_state=SEED
    )
    lr_full.fit(K_tr_ideal, y_train)

    # Train 10-fold CV ensemble strictly on train.csv (same architecture as train_qiskit_kernel.py)
    print(f"Training {N_FOLDS_CLASSICAL}-fold Hybrid Ensemble strictly on train.csv (8,000 rows)...")
    X_tr_eng = add_interaction_features(tr_log)
    X_va_eng = add_interaction_features(va_log)
    skf = StratifiedKFold(n_splits=N_FOLDS_CLASSICAL, shuffle=True, random_state=SEED)
    splits = list(skf.split(X_tr_eng, y_train))

    oof_qk = np.zeros((len(train_df), 3), dtype=np.float64)
    oof_hgb = np.zeros((len(train_df), 3), dtype=np.float64)
    oof_et = np.zeros((len(train_df), 3), dtype=np.float64)
    val_probs_hgb = np.zeros((len(val_df), 3), dtype=np.float64)
    val_probs_et = np.zeros((len(val_df), 3), dtype=np.float64)

    for fold, (tr_i, va_i) in enumerate(splits):
        y_sub = y_train[tr_i]
        lr_f = LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=3000, random_state=SEED + fold
        ).fit(K_tr_ideal[tr_i], y_sub)
        oof_qk[va_i] = lr_f.predict_proba(K_tr_ideal[va_i])

        hgb = HistGradientBoostingClassifier(
            max_depth=5,
            learning_rate=0.05,
            max_iter=300,
            l2_regularization=5.0,
            min_samples_leaf=30,
            class_weight="balanced",
            random_state=SEED + fold,
        ).fit(X_tr_eng[tr_i], y_sub)
        oof_hgb[va_i] = hgb.predict_proba(X_tr_eng[va_i])
        val_probs_hgb += hgb.predict_proba(X_va_eng) / N_FOLDS_CLASSICAL

        et = ExtraTreesClassifier(
            n_estimators=400,
            max_depth=10,
            min_samples_leaf=15,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=SEED + fold,
        ).fit(X_tr_eng[tr_i], y_sub)
        oof_et[va_i] = et.predict_proba(X_tr_eng[va_i])
        val_probs_et += et.predict_proba(X_va_eng) / N_FOLDS_CLASSICAL

    oof_hybrid = 0.35 * oof_qk + 0.45 * oof_hgb + 0.20 * oof_et
    best_weights, cv_oof_score, default_oof_score = search_best_weights_cv(
        oof_hybrid, y_train, splits
    )
    print(
        f"Train OOF Hybrid: argmax={default_oof_score:.2f}/70 | "
        f"CV-tuned={cv_oof_score:.2f}/70 (weights={tuple(round(w, 3) for w in best_weights)})"
    )

    # 2. Connect to IBM Quantum & build 6-way spatially packed ISA PUB circuits
    channel = os.environ.get("IBM_QUANTUM_CHANNEL", "ibm_quantum_platform")
    instance = os.environ.get("IBM_QUANTUM_INSTANCE", DEFAULT_IBM_INSTANCE)
    service = QiskitRuntimeService(channel=channel, token=token, instance=instance)

    if args.job_id:
        job = service.job(args.job_id)
        backend = job.backend()
        print(f"Fetched existing IBM Quantum job {args.job_id} on {backend.name} ({job.status()})")
    else:
        backend = service.least_busy(operational=True, simulator=False, min_num_qubits=96)
        print(f"Selected real IBM QPU: {backend.name} ({backend.num_qubits} qubits)")

    patches = select_isolated_chains(backend, num_patches=PATCHES_PER_PUB)
    print(f"Selected {len(patches)} isolated 8-qubit chains (1-hop idle buffer):")
    for idx, p in enumerate(patches):
        print(
            f"  Patch {idx}: qubits={p['qubits']} | "
            f"mean_2Q_err={p['mean_twoq_err']:.4f} | mean_RO_err={p['mean_ro_err']:.4f}"
        )

    X_lm_scaled = KERNEL_SCALE * X_lm
    X_all_inputs_scaled = KERNEL_SCALE * np.vstack([X_va_q, X_cal])  # (1024, 16)
    pub_circuits, patch_meta = build_packed_isa_pub_circuits(
        backend=backend,
        patches=patches,
        X_landmarks_scaled=X_lm_scaled,
        verify_sample_scaled=X_all_inputs_scaled[0],
    )
    print(
        f"Verified all {M_LANDMARKS} transpiled 8-qubit overlap patches natively on {backend.name}.target "
        f"(max Statevector diff = {max(m['exact_sv_diff'] for m in patch_meta):.2e})"
    )

    pubs = [
        (qc, align_param_matrix(qc, X_all_inputs_scaled))
        for qc in pub_circuits
    ]
    total_overlaps = len(X_all_inputs_scaled) * M_LANDMARKS
    total_shots_all = len(pubs) * len(X_all_inputs_scaled) * shots
    print(
        f"Prepared {len(pubs)} parameterized PUBs x {len(X_all_inputs_scaled)} bindings "
        f"({len(X_va_q)} val + {len(X_cal)} train-cal) = {total_overlaps:,} real 8-qubit overlaps "
        f"({total_shots_all:,} total shots)"
    )

    if args.dry_run:
        print("DRY RUN COMPLETE: ISA circuits, target validation, and exact statevector checks passed.")
        return

    # 3. Submit or retrieve IBM Quantum Runtime job
    if not args.job_id:
        sampler = Sampler(mode=backend)
        try:
            sampler.options.dynamical_decoupling.enable = True
            sampler.options.dynamical_decoupling.sequence_type = "XY4"
            dd_status = "enabled (XY4)"
        except Exception:
            dd_status = "default"
        print(f"Submitting to real IBM QPU {backend.name} (DD={dd_status}, shots={shots})...")
        job = sampler.run(pubs, shots=shots)
        job_id = job.job_id()
        dashboard_url = f"https://quantum.cloud.ibm.com/jobs/{job_id}"
        print("=" * 76)
        print(f"SUBMITTED REAL IBM QPU FULL-VALIDATION JOB ID: {job_id}")
        print(f"IBM Quantum Dashboard URL:                     {dashboard_url}")
        print("=" * 76)
    else:
        job_id = job.job_id()
        dashboard_url = f"https://quantum.cloud.ibm.com/jobs/{job_id}"
        dd_status = "enabled (XY4)"

    result = job.result()
    completed_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    # 4. Extract all 1,000 validation rows + 24 train-only calibration rows from QPU bitarrays
    n_total = len(X_all_inputs_scaled)
    K_all_qpu_raw = np.hstack(
        [extract_zero_probabilities(result[p_i], n_total, shots) for p_i in range(len(pubs))]
    )
    K_va_qpu_raw = K_all_qpu_raw[: len(X_va_q)]      # (1000, 12)
    K_cal_qpu_raw = K_all_qpu_raw[len(X_va_q) :]     # (24, 12)

    # Strictly train-only per-patch linear noise calibration (zero validation leakage)
    cal_params = []
    K_va_qpu_cal = np.zeros_like(K_va_qpu_raw)
    for m in range(M_LANDMARKS):
        slope, intercept = np.polyfit(K_cal_qpu_raw[:, m], K_cal_ideal[:, m], 1)
        K_va_qpu_cal[:, m] = np.clip(slope * K_va_qpu_raw[:, m] + intercept, 0.0, 1.0)
        r_m, _ = pearsonr(K_va_ideal[:, m], K_va_qpu_raw[:, m])
        cal_params.append(
            {
                "landmark_idx": m,
                "landmark_id": str(id_lm[m]),
                "landmark_class": CLASS_NAMES[int(y_lm[m])],
                "cal_slope": float(slope),
                "cal_intercept": float(intercept),
                "raw_mean": float(np.mean(K_va_qpu_raw[:, m])),
                "ideal_mean": float(np.mean(K_va_ideal[:, m])),
                "pearson_r_val_1000": float(r_m),
            }
        )

    r_raw_all, p_raw_all = pearsonr(K_va_ideal.ravel(), K_va_qpu_raw.ravel())
    rho_raw_all, _ = spearmanr(K_va_ideal.ravel(), K_va_qpu_raw.ravel())
    r_cal_all, p_cal_all = pearsonr(K_va_ideal.ravel(), K_va_qpu_cal.ravel())
    rho_cal_all, _ = spearmanr(K_va_ideal.ravel(), K_va_qpu_cal.ravel())
    mae_cal_all = float(np.mean(np.abs(K_va_ideal - K_va_qpu_cal)))

    # 5. Run the trained classifier on ALL 1,000 validation rows using REAL IBM QPU kernels
    probs_qk_ideal = lr_full.predict_proba(K_va_ideal)
    probs_qk_qpu_raw = lr_full.predict_proba(K_va_qpu_raw)
    probs_qk_qpu_cal = lr_full.predict_proba(K_va_qpu_cal)

    probs_hybrid_ideal = 0.35 * probs_qk_ideal + 0.45 * val_probs_hgb + 0.20 * val_probs_et
    probs_hybrid_qpu_cal = 0.35 * probs_qk_qpu_cal + 0.45 * val_probs_hgb + 0.20 * val_probs_et

    preds_pure_ideal = np.argmax(probs_qk_ideal, axis=1)
    preds_pure_qpu_cal = np.argmax(probs_qk_qpu_cal, axis=1)
    preds_hybrid_ideal_argmax = np.argmax(probs_hybrid_ideal, axis=1)
    preds_hybrid_qpu_argmax = np.argmax(probs_hybrid_qpu_cal, axis=1)
    preds_hybrid_ideal_tuned = predict_with_weights(probs_hybrid_ideal, best_weights)
    preds_hybrid_qpu_tuned = predict_with_weights(probs_hybrid_qpu_cal, best_weights)

    m_pure_ideal = compute_detailed_metrics(y_val, preds_pure_ideal)
    m_pure_qpu = compute_detailed_metrics(y_val, preds_pure_qpu_cal)
    m_hyb_ideal_arg = compute_detailed_metrics(y_val, preds_hybrid_ideal_argmax)
    m_hyb_qpu_arg = compute_detailed_metrics(y_val, preds_hybrid_qpu_argmax)
    m_hyb_ideal_tun = compute_detailed_metrics(y_val, preds_hybrid_ideal_tuned)
    m_hyb_qpu_tun = compute_detailed_metrics(y_val, preds_hybrid_qpu_tuned)

    agree_pure = float(np.mean(preds_pure_qpu_cal == preds_pure_ideal))
    agree_hybrid = float(np.mean(preds_hybrid_qpu_tuned == preds_hybrid_ideal_tuned))

    # 6. Build full report, save artifacts & plot
    lines = [
        "=" * 78,
        "QUANTUM CYBERSHIELD — FULL 1,000-ROW VALIDATION ON REAL IBM QUANTUM HARDWARE",
        "=" * 78,
        f"Completed Timestamp:      {completed_utc}",
        f"IBM Quantum Backend:      {backend.name} ({backend.num_qubits} physical qubits)",
        f"Job ID:                   {job_id}",
        f"Dashboard URL:            {dashboard_url}",
        f"Validation Rows Executed: {len(val_df)} / {len(val_df)} (100% of validation.csv)",
        f"Landmarks Executed:       {M_LANDMARKS} stratified train.csv landmarks (scale={KERNEL_SCALE})",
        f"Total Real QPU Overlaps:  {len(val_df) * M_LANDMARKS:,} validation + {N_CAL_TRAIN * M_LANDMARKS} train-cal",
        f"Spatial Parallelism:      {PATCHES_PER_PUB} isolated 8-qubit chains per PUB ({len(pubs)} PUBs)",
        f"Shots per Binding:        {shots} | Dynamical Decoupling: {dd_status}",
        "",
        "Kernel Fidelity Agreement Across All 12,000 Real IBM QPU Validation Overlaps:",
        f"  Raw QPU vs. Ideal:        Pearson r = {r_raw_all:.4f} (p={p_raw_all:.2e}) | Spearman rho = {rho_raw_all:.4f}",
        f"  Train-Cal QPU vs. Ideal:  Pearson r = {r_cal_all:.4f} (p={p_cal_all:.2e}) | Spearman rho = {rho_cal_all:.4f} | MAE = {mae_cal_all:.4f}",
        f"  Prediction Agreement:     Pure QK = {agree_pure*100:.2f}% | Hybrid = {agree_hybrid*100:.2f}%",
        "",
    ]
    lines += format_metrics_block(
        "1. PURE REAL IBM QPU QUANTUM KERNEL (100% Hardware Features, 1,000 Validation Rows)",
        m_pure_qpu,
    )
    lines += format_metrics_block(
        "   [Reference] Pure Ideal Statevector Quantum Kernel (Same 12 Landmarks)",
        m_pure_ideal,
    )
    lines += format_metrics_block(
        "2. HYBRID REAL IBM QPU + CLASSICAL ENSEMBLE (35% Real QPU + 45% HGB + 20% ET, CV-Tuned)",
        m_hyb_qpu_tun,
    )
    lines += format_metrics_block(
        "   [Reference] Hybrid Ideal Statevector + Classical Ensemble (CV-Tuned)",
        m_hyb_ideal_tun,
    )
    lines += format_metrics_block(
        "3. HYBRID REAL IBM QPU + CLASSICAL ENSEMBLE (Default Argmax)",
        m_hyb_qpu_arg,
    )

    report_text = "\n".join(lines) + "\n"
    report_path = HERE / "hardware_validation_report.txt"
    report_path.write_text(report_text, encoding="utf-8")

    # Save per-row predictions CSV
    pred_df = pd.DataFrame(
        {
            "sample_id": val_df["sample_id"],
            "true_label": y_val,
            "pure_qpu_pred": preds_pure_qpu_cal,
            "pure_ideal_pred": preds_pure_ideal,
            "hybrid_qpu_pred": preds_hybrid_qpu_tuned,
            "hybrid_ideal_pred": preds_hybrid_ideal_tuned,
            "hybrid_qpu_p_benign": probs_hybrid_qpu_cal[:, 0],
            "hybrid_qpu_p_loud": probs_hybrid_qpu_cal[:, 1],
            "hybrid_qpu_p_stealth": probs_hybrid_qpu_cal[:, 2],
        }
    )
    pred_csv_path = HERE / "hardware_validation_predictions.csv"
    pred_df.to_csv(pred_csv_path, index=False)

    # Save structured JSON
    json_payload = {
        "completed_utc": completed_utc,
        "backend_name": backend.name,
        "backend_num_qubits": int(backend.num_qubits),
        "job_id": job_id,
        "dashboard_url": dashboard_url,
        "validation_rows": int(len(val_df)),
        "m_landmarks": M_LANDMARKS,
        "total_val_overlaps": int(len(val_df) * M_LANDMARKS),
        "train_calibration_rows": N_CAL_TRAIN,
        "shots": shots,
        "dynamical_decoupling": dd_status,
        "cv_tuned_weights": [float(w) for w in best_weights],
        "kernel_agreement": {
            "raw_pearson_r": float(r_raw_all),
            "raw_spearman_rho": float(rho_raw_all),
            "cal_pearson_r": float(r_cal_all),
            "cal_spearman_rho": float(rho_cal_all),
            "cal_mae": mae_cal_all,
            "pure_pred_agreement": agree_pure,
            "hybrid_pred_agreement": agree_hybrid,
        },
        "patches": patch_meta,
        "per_landmark_calibration": cal_params,
        "metrics": {
            "pure_qpu": m_pure_qpu,
            "pure_ideal": m_pure_ideal,
            "hybrid_qpu_tuned": m_hyb_qpu_tun,
            "hybrid_ideal_tuned": m_hyb_ideal_tun,
            "hybrid_qpu_argmax": m_hyb_qpu_arg,
            "hybrid_ideal_argmax": m_hyb_ideal_arg,
        },
    }
    json_path = HERE / "hardware_validation_results.json"
    json_path.write_text(json.dumps(json_payload, indent=2) + "\n", encoding="utf-8")

    plot_path = HERE / "hardware_validation_plot.png"
    save_validation_plot(
        K_va_ideal=K_va_ideal,
        K_va_qpu_cal=K_va_qpu_cal,
        r_all=float(r_cal_all),
        rho_all=float(rho_cal_all),
        metrics_pure_qpu=m_pure_qpu,
        metrics_pure_ideal=m_pure_ideal,
        metrics_hybrid_qpu=m_hyb_qpu_tun,
        metrics_hybrid_ideal=m_hyb_ideal_tun,
        backend_name=backend.name,
        job_id=job_id,
        out_path=plot_path,
    )

    print(report_text)
    print(f"Saved full report:      {report_path}")
    print(f"Saved JSON results:     {json_path}")
    print(f"Saved predictions CSV:  {pred_csv_path}")
    print(f"Saved figure:           {plot_path}")


if __name__ == "__main__":
    main()
