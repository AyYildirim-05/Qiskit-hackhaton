"""Solution 1: Hybrid Quantum Kernel + Regularized Classical Ensemble (Qiskit).

Pipeline architecture:
1. log1p preprocessing for skewed positive network features
2. Blended shift-triggered unsupervised quantile alignment in log1p space
3. 20-fold stratified ensemble combining:
  - 0.35 x Qiskit 8-qubit all-16-feature 3-scale quantum kernel + LogisticRegression
  - 0.45 x Regularized HistGradientBoosting on log1p + stealth interaction features
  - 0.20 x Regularized ExtraTreesClassifier on log1p + stealth interaction features
4. Out-of-fold validated threshold weight tuning on 20-fold train.csv OOF predictions
5. Honest holdout evaluation on untouched validation.csv + hidden CSV submissions
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, precision_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import MinMaxScaler, RobustScaler

from quantum_kernel import dense_quantum_kernel_matrix, verify_vectorized_matches_qiskit

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
DEFAULT_MODEL_PATH = HERE / "model_bundle.joblib"
SEED = 42

SKEWED_POSITIVE_FEATURES = (
    "duration_s",
    "packet_count",
    "mean_interarrival_ms",
    "out_in_byte_ratio",
    "connections_per_min",
    "unique_destinations",
    "port_diversity",
    "failure_ratio",
    "historical_deviation",
)

# Explicit stealth-first qubit slot ordering:
# First 8 (RY slots): strongest stealth-vs-benign discriminators + invariant ratios.
# Next 8 (RX slots): remaining traffic volume/size/timing features.
STEALTH_FIRST_ORDER = (
    "periodicity",
    "out_in_byte_ratio",
    "failure_ratio",
    "unique_destinations",
    "temporal_correlation",
    "burstiness",
    "historical_deviation",
    "port_diversity",
    "duration_s",
    "packet_count",
    "mean_packet_bytes",
    "std_packet_bytes",
    "mean_interarrival_ms",
    "cv_interarrival",
    "connections_per_min",
    "packet_size_entropy",
)


def competition_score(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute the exact 70-point Quantum StealthShield competition metric."""
    macro_f1 = f1_score(
        y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0
    )
    pts_macro = 25.0 * macro_f1

    stealth_f1 = f1_score(y_true == 2, y_pred == 2, zero_division=0)
    pts_stealth_f1 = 10.0 * stealth_f1

    stealth_prec = precision_score(y_true == 2, y_pred == 2, zero_division=0)
    pts_stealth_prec = 10.0 * stealth_prec

    stealth_mask = y_true == 2
    benign_mask = y_true == 0
    stealth_recall = (
        float(np.mean(y_pred[stealth_mask] == 2)) if np.any(stealth_mask) else 0.0
    )
    benign_not_attack = (
        float(np.mean(y_pred[benign_mask] == 0)) if np.any(benign_mask) else 0.0
    )
    pts_catches = 15.0 * (stealth_recall * benign_not_attack)

    benign_not_stealth = (
        float(np.mean(y_pred[benign_mask] != 2)) if np.any(benign_mask) else 0.0
    )
    pts_names = 10.0 * (stealth_recall * benign_not_stealth)

    total = pts_macro + pts_stealth_f1 + pts_stealth_prec + pts_catches + pts_names
    return {
        "total_70": float(total),
        "macro_f1": float(macro_f1),
        "stealth_f1": float(stealth_f1),
        "stealth_prec": float(stealth_prec),
        "stealth_recall": stealth_recall,
        "benign_not_attack": benign_not_attack,
    }


def _fast_total_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fast confusion-matrix implementation matching competition_score['total_70']."""
    cm = np.bincount(y_true * 3 + y_pred, minlength=9).reshape(3, 3)
    tp = np.diag(cm).astype(np.float64)
    row_sum = cm.sum(axis=1).astype(np.float64)
    col_sum = cm.sum(axis=0).astype(np.float64)

    denom_f1 = 2.0 * tp + (row_sum - tp) + (col_sum - tp)
    f1s = np.divide(2.0 * tp, denom_f1, out=np.zeros(3), where=denom_f1 > 0)
    macro_f1 = float(np.mean(f1s))

    stealth_f1 = float(f1s[2])
    stealth_prec = float(tp[2] / col_sum[2]) if col_sum[2] > 0 else 0.0
    stealth_recall = float(tp[2] / row_sum[2]) if row_sum[2] > 0 else 0.0
    benign_not_attack = float(cm[0, 0] / row_sum[0]) if row_sum[0] > 0 else 0.0
    benign_not_stealth = (
        float((row_sum[0] - cm[0, 2]) / row_sum[0]) if row_sum[0] > 0 else 0.0
    )

    return (
        25.0 * macro_f1
        + 10.0 * stealth_f1
        + 10.0 * stealth_prec
        + 15.0 * (stealth_recall * benign_not_attack)
        + 10.0 * (stealth_recall * benign_not_stealth)
    )


def report_distribution_shift(
    train_df: pd.DataFrame,
    datasets: dict[str, pd.DataFrame],
    feature_cols: list[str],
) -> pd.DataFrame:
    """Measure Kolmogorov-Smirnov distribution shift against train.csv."""
    rows = []
    for col in feature_cols:
        row = {"feature": col}
        for name, df in datasets.items():
            row[f"ks_{name}"] = float(
                ks_2samp(train_df[col].values, df[col].values).statistic
            )
        rows.append(row)
    sort_col = [c for c in rows[0] if c.startswith("ks_")][-1]
    shift_df = pd.DataFrame(rows).sort_values(sort_col, ascending=False)
    print("\n--- Distribution Shift (KS statistic vs. train.csv) ---")
    print(shift_df.to_string(index=False))
    return shift_df


def to_log_frame(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Apply log1p to skewed positive features so multiplicative shift becomes additive."""
    out = df[feature_cols].astype(np.float64).copy()
    for col in SKEWED_POSITIVE_FEATURES:
        if col in out.columns:
            out[col] = np.log1p(np.maximum(out[col].values, 0.0))
    return out


def add_interaction_features(df_log: pd.DataFrame) -> np.ndarray:
    """Add compact stealth-focused domain interaction features in log1p space."""
    eng = df_log.copy()
    eng["per_x_outin"] = eng["periodicity"] * eng["out_in_byte_ratio"]
    eng["per_x_fail"] = eng["periodicity"] * eng["failure_ratio"]
    eng["outin_x_fail"] = eng["out_in_byte_ratio"] * eng["failure_ratio"]
    eng["per_x_temp"] = eng["periodicity"] * eng["temporal_correlation"]
    eng["stealth_sum"] = (
        eng["periodicity"] + eng["out_in_byte_ratio"] + eng["failure_ratio"]
    )
    eng["byte_cv"] = eng["std_packet_bytes"] / (eng["mean_packet_bytes"] + 1e-3)
    return eng.values


def align_shifted_domain(
    ref_df: pd.DataFrame,
    target_df: pd.DataFrame,
    dataset_ks_trigger: float = 0.10,
    feature_ks_trigger: float = 0.05,
    blend_alpha: float = 0.5,
    n_quantiles: int = 201,
) -> tuple[pd.DataFrame, list[str]]:
    """Blended unsupervised quantile alignment in log1p space for shifted domains."""
    X_ref = ref_df.values
    X_tgt = target_df.values
    ks_stats = [
        float(ks_2samp(X_ref[:, j], X_tgt[:, j]).statistic)
        for j in range(X_ref.shape[1])
    ]
    if max(ks_stats) <= dataset_ks_trigger:
        return target_df.copy(), []

    X_aligned = X_tgt.copy()
    q_grid = np.linspace(0.0, 1.0, n_quantiles)
    aligned_names: list[str] = []
    cols = list(ref_df.columns)
    for j, stat in enumerate(ks_stats):
        if stat > feature_ks_trigger:
            q_ref = np.quantile(X_ref[:, j], q_grid)
            q_tgt = np.quantile(X_tgt[:, j], q_grid)
            mapped = np.interp(X_tgt[:, j], q_tgt, q_ref)
            X_aligned[:, j] = (1.0 - blend_alpha) * X_tgt[:, j] + blend_alpha * mapped
            aligned_names.append(cols[j])
    return pd.DataFrame(X_aligned, columns=cols, index=target_df.index), aligned_names


def predict_with_weights(
    probs: np.ndarray,
    weights: tuple[float, float, float],
) -> np.ndarray:
    """Apply class probability multipliers before argmax."""
    scaled = probs * np.asarray(weights, dtype=np.float64)[None, :]
    return np.argmax(scaled, axis=1)


def search_best_weights_cv(
    oof_probs: np.ndarray,
    y_true: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[tuple[float, float, float], float, float]:
    """Fit class multipliers on training folds and evaluate strictly on held-out folds."""
    y_true_int = y_true.astype(np.int64)
    default_oof_score = _fast_total_score(y_true_int, np.argmax(oof_probs, axis=1))

    fold_weights: list[np.ndarray] = []
    cv_val_scores: list[float] = []

    w0_grid = np.linspace(0.7, 1.5, 9)
    w1_grid = np.linspace(0.6, 1.2, 7)
    w2_grid = np.linspace(0.9, 2.0, 12)

    for tr_idx, va_idx in cv_splits:
        best_tr_score = -1.0
        best_w = np.array([1.0, 1.0, 1.0], dtype=np.float64)

        for w0 in w0_grid:
            for w1 in w1_grid:
                for w2 in w2_grid:
                    w = np.array([w0, w1, w2], dtype=np.float64)
                    preds_tr = predict_with_weights(oof_probs[tr_idx], tuple(w))
                    s = _fast_total_score(y_true_int[tr_idx], preds_tr)
                    if s > best_tr_score:
                        best_tr_score = s
                        best_w = w

        fold_weights.append(best_w)
        preds_va = predict_with_weights(oof_probs[va_idx], tuple(best_w))
        cv_val_scores.append(_fast_total_score(y_true_int[va_idx], preds_va))

    mean_weights = tuple(float(x) for x in np.mean(fold_weights, axis=0))
    mean_cv_score = float(np.mean(cv_val_scores))

    if mean_cv_score > default_oof_score:
        return mean_weights, mean_cv_score, default_oof_score
    return (1.0, 1.0, 1.0), default_oof_score, default_oof_score


def fit_and_evaluate(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    n_folds: int = 20,
    m_landmarks: int = 400,
    reps: int = 1,
    scales: Sequence[float] = (0.25, 0.5, 1.0),
    qk_weight: float = 0.35,
    hgb_weight: float = 0.45,
    et_weight: float = 0.20,
    c_reg: float = 1.0,
    seed: int = SEED,
) -> dict:
    """Fit K-fold hybrid Qiskit Quantum Kernel + HGB + ExtraTrees ensemble."""
    assert np.isclose(qk_weight + hgb_weight + et_weight, 1.0), (
        "Ensemble model weights must sum to 1.0"
    )
    max_diff = verify_vectorized_matches_qiskit(num_features=16, reps=reps)
    print(
        f"Verified vectorized quantum statevectors against Qiskit (max diff={max_diff:.2e})"
    )

    feature_cols = sorted(
        [c for c in train_df.columns if c not in ("sample_id", "label")]
    )
    quantum_cols = [c for c in STEALTH_FIRST_ORDER if c in feature_cols]
    tr_log = to_log_frame(train_df, feature_cols)
    y_train = train_df["label"].values
    y_val = val_df["label"].values

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    splits = list(skf.split(tr_log.values, y_train))

    oof_qk = np.zeros((len(train_df), 3), dtype=np.float64)
    oof_hgb = np.zeros((len(train_df), 3), dtype=np.float64)
    oof_et = np.zeros((len(train_df), 3), dtype=np.float64)
    fold_models = []

    for fold, (tr_idx, va_idx) in enumerate(splits):
        tr_sub = tr_log.iloc[tr_idx]
        va_sub = tr_log.iloc[va_idx]
        y_tr_sub = y_train[tr_idx]

        # 1. Quantum Kernel branch (8-qubit dense 3-scale + LogisticRegression)
        robust = RobustScaler()
        angle_scaler = MinMaxScaler(feature_range=(0.0, np.pi))
        X_tr_q = angle_scaler.fit_transform(
            np.clip(robust.fit_transform(tr_sub[quantum_cols].values), -5.0, 5.0)
        )
        X_va_q = angle_scaler.transform(
            np.clip(robust.transform(va_sub[quantum_cols].values), -5.0, 5.0)
        )

        sss = StratifiedShuffleSplit(
            n_splits=1, train_size=m_landmarks, random_state=seed + fold
        )
        lm_idx, _ = next(sss.split(X_tr_q, y_tr_sub))
        X_landmarks = X_tr_q[lm_idx]

        K_tr = dense_quantum_kernel_matrix(
            X_tr_q, X_landmarks, reps=reps, scales=scales
        )
        K_va = dense_quantum_kernel_matrix(
            X_va_q, X_landmarks, reps=reps, scales=scales
        )
        lr = LogisticRegression(
            C=c_reg,
            class_weight="balanced",
            max_iter=3000,
            random_state=seed + fold,
        )
        lr.fit(K_tr, y_tr_sub)
        oof_qk[va_idx] = lr.predict_proba(K_va)

        # 2. Regularized HistGradientBoosting branch on log1p + interactions
        X_tr_eng = add_interaction_features(tr_sub)
        X_va_eng = add_interaction_features(va_sub)
        hgb = HistGradientBoostingClassifier(
            max_depth=5,
            learning_rate=0.05,
            max_iter=300,
            l2_regularization=5.0,
            min_samples_leaf=30,
            class_weight="balanced",
            random_state=seed + fold,
        )
        hgb.fit(X_tr_eng, y_tr_sub)
        oof_hgb[va_idx] = hgb.predict_proba(X_va_eng)

        # 3. Regularized ExtraTrees branch on log1p + interactions
        et = ExtraTreesClassifier(
            n_estimators=400,
            max_depth=10,
            min_samples_leaf=15,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed + fold,
        )
        et.fit(X_tr_eng, y_tr_sub)
        oof_et[va_idx] = et.predict_proba(X_va_eng)

        fold_models.append(
            {
                "robust": robust,
                "angle_scaler": angle_scaler,
                "X_landmarks": X_landmarks,
                "lr": lr,
                "hgb": hgb,
                "et": et,
            }
        )

    oof_probs = qk_weight * oof_qk + hgb_weight * oof_hgb + et_weight * oof_et
    best_weights, cv_oof_score, default_oof_score = search_best_weights_cv(
        oof_probs, y_train, splits
    )
    print(f"{n_folds}-Fold Train OOF (argmax):    {default_oof_score:.2f}/70")
    print(
        f"{n_folds}-Fold Train OOF (CV-tuned):  {cv_oof_score:.2f}/70 with weights={best_weights}"
    )

    model_bundle = {
        "feature_cols": feature_cols,
        "quantum_cols": quantum_cols,
        "tr_log_ref": tr_log,
        "fold_models": fold_models,
        "qk_weight": qk_weight,
        "hgb_weight": hgb_weight,
        "et_weight": et_weight,
        "reps": reps,
        "scales": tuple(scales),
        "best_weights": best_weights,
        "oof_score": cv_oof_score,
    }

    # Honest untouched holdout evaluation on validation.csv
    val_probs = predict_proba_dataset(val_df, model_bundle, label="validation")
    default_metrics = competition_score(y_val, np.argmax(val_probs, axis=1))
    val_preds = predict_with_weights(val_probs, best_weights)
    val_metrics = competition_score(y_val, val_preds)

    print(f"Untouched Validation (argmax): {default_metrics['total_70']:.2f}/70")
    print(f"Untouched Validation (tuned):  {val_metrics['total_70']:.2f}/70")
    print("Holdout Validation Breakdown: ", val_metrics)
    print(
        classification_report(
            y_val,
            val_preds,
            labels=[0, 1, 2],
            target_names=["0_benign", "1_loud", "2_stealth"],
            digits=4,
        )
    )
    model_bundle["val_metrics"] = val_metrics
    return model_bundle


def predict_proba_dataset(
    df: pd.DataFrame,
    model_bundle: dict,
    label: str = "test",
) -> np.ndarray:
    """Predict averaged K-fold hybrid probabilities with shift-triggered alignment."""
    df_log = to_log_frame(df, model_bundle["feature_cols"])
    df_log, aligned = align_shifted_domain(model_bundle["tr_log_ref"], df_log)
    if aligned:
        print(
            f"[{label}] Domain shift detected -> quantile-aligned {len(aligned)} features: {aligned}"
        )
    else:
        print(f"[{label}] No significant shift detected; using train scaling directly.")

    X_q_raw = df_log[model_bundle["quantum_cols"]].values
    X_eng = add_interaction_features(df_log)
    n_folds = len(model_bundle["fold_models"])
    qk_weight = model_bundle["qk_weight"]
    hgb_weight = model_bundle["hgb_weight"]
    et_weight = model_bundle["et_weight"]

    probs_qk = np.zeros((len(df), 3), dtype=np.float64)
    probs_hgb = np.zeros((len(df), 3), dtype=np.float64)
    probs_et = np.zeros((len(df), 3), dtype=np.float64)

    for fm in model_bundle["fold_models"]:
        X_q = fm["angle_scaler"].transform(
            np.clip(fm["robust"].transform(X_q_raw), -5.0, 5.0)
        )
        K_test = dense_quantum_kernel_matrix(
            X_q,
            fm["X_landmarks"],
            reps=model_bundle["reps"],
            scales=model_bundle["scales"],
        )
        probs_qk += fm["lr"].predict_proba(K_test) / n_folds
        probs_hgb += fm["hgb"].predict_proba(X_eng) / n_folds
        probs_et += fm["et"].predict_proba(X_eng) / n_folds

    return qk_weight * probs_qk + hgb_weight * probs_hgb + et_weight * probs_et


def predict_dataset(
    df: pd.DataFrame, model_bundle: dict, label: str = "test"
) -> np.ndarray:
    """Predict class labels (0, 1, 2) using the fitted hybrid model and OOF weights."""
    probs = predict_proba_dataset(df, model_bundle, label=label)
    return predict_with_weights(probs, model_bundle["best_weights"])


def make_submission(
    df: pd.DataFrame,
    model_bundle: dict,
    out_path: Path,
    label: str = "test",
) -> None:
    """Generate and validate a competition submission CSV."""
    preds = predict_dataset(df, model_bundle, label=label)
    sub = pd.DataFrame(
        {
            "sample_id": df["sample_id"],
            "predicted_label": preds.astype(int),
        }
    )
    assert len(sub) == len(df), f"Expected {len(df)} rows, got {len(sub)}"
    assert set(sub["predicted_label"]).issubset({0, 1, 2}), "Invalid labels found!"
    sub.to_csv(out_path, index=False)
    print(
        f"Saved {out_path.name} ({len(sub)} rows) | class counts: "
        f"{sub['predicted_label'].value_counts().sort_index().to_dict()}"
    )


def save_model_bundle(
    model_bundle: dict,
    out_path: Path = DEFAULT_MODEL_PATH,
) -> Path:
    """Persist the trained hybrid model bundle to disk for fast live demo inference."""
    out_path = Path(out_path)
    joblib.dump(model_bundle, out_path, compress=3)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Saved trained model bundle to {out_path.name} ({size_mb:.2f} MB)")
    return out_path


def load_model_bundle(model_path: Path = DEFAULT_MODEL_PATH) -> dict:
    """Load a previously saved hybrid model bundle from disk."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved model not found at {model_path}. "
            "Run `python train_qiskit_kernel.py` once to train and save it."
        )
    return joblib.load(model_path)


def run_pipeline(
    data_dir: Path = DATA_DIR,
    out_dir: Path = HERE,
    save_model: bool = True,
    model_path: Path | None = None,
) -> dict:
    """Load data, train the hybrid Qiskit kernel pipeline, save model, and write hidden submissions."""
    train_df = pd.read_csv(data_dir / "train.csv")
    val_df = pd.read_csv(data_dir / "validation.csv")
    test_a_df = pd.read_csv(data_dir / "test_hidden_a.csv")
    test_b_df = pd.read_csv(data_dir / "test_hidden_b.csv")

    feature_cols = sorted(
        [c for c in train_df.columns if c not in ("sample_id", "label")]
    )
    report_distribution_shift(
        train_df,
        {"val": val_df, "hidden_a": test_a_df, "hidden_b": test_b_df},
        feature_cols,
    )

    model_bundle = fit_and_evaluate(train_df, val_df)
    if save_model:
        target_model_path = model_path or (out_dir / DEFAULT_MODEL_PATH.name)
        save_model_bundle(model_bundle, target_model_path)
    make_submission(
        test_a_df,
        model_bundle,
        out_dir / "submission_hidden_a.csv",
        label="hidden_a",
    )
    make_submission(
        test_b_df,
        model_bundle,
        out_dir / "submission_hidden_b.csv",
        label="hidden_b",
    )
    return model_bundle


if __name__ == "__main__":
    run_pipeline()
