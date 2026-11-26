"""Fast Live Demo Inference Script — loads saved model_bundle.joblib without retraining.

Usage:
    python demo_predict.py
    python demo_predict.py --csv data/validation.csv --show 10
    python demo_predict.py --csv data/test_hidden_a.csv --show 10
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from train_qiskit_kernel import (
    DATA_DIR,
    DEFAULT_MODEL_PATH,
    competition_score,
    load_model_bundle,
    predict_proba_dataset,
    predict_with_weights,
)

CLASS_NAMES = {0: "0_benign", 1: "1_loud", 2: "2_stealth"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run fast live demo inference using the saved hybrid quantum model."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to saved model_bundle.joblib",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DATA_DIR / "validation.csv",
        help="CSV dataset to predict on (default: data/validation.csv)",
    )
    parser.add_argument(
        "--show",
        type=int,
        default=10,
        help="Number of example predictions to display",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    t0 = time.perf_counter()
    model_bundle = load_model_bundle(args.model)
    t_load = time.perf_counter() - t0
    print(f"Loaded {args.model.name} in {t_load:.2f}s (no retraining needed)")

    df = pd.read_csv(args.csv)
    t1 = time.perf_counter()
    probs = predict_proba_dataset(df, model_bundle, label=args.csv.stem)
    preds = predict_with_weights(probs, model_bundle["best_weights"])
    t_pred = time.perf_counter() - t1
    print(f"Predicted {len(df)} flows in {t_pred:.2f}s\n")

    if "label" in df.columns:
        y_true = df["label"].values.astype(int)
        metrics = competition_score(y_true, preds)
        cm = confusion_matrix(y_true, preds, labels=[0, 1, 2])

        print("=== Per-Class Accuracy ===")
        for cls in (0, 1, 2):
            correct = int(cm[cls, cls])
            total = int(cm[cls].sum())
            pct = 100.0 * correct / total if total else 0.0
            print(f"  {CLASS_NAMES[cls]:<10}: {correct:4d} / {total:<4d} ({pct:5.2f}%)")
        overall_correct = int(np.trace(cm))
        print(
            f"  {'OVERALL':<10}: {overall_correct:4d} / {len(df):<4d} "
            f"({100.0 * overall_correct / len(df):5.2f}%)"
        )

        print(f"\nCompetition Score: {metrics['total_70']:.2f} / 70.00")
        print(
            f"  Macro F1: {metrics['macro_f1']:.4f} | "
            f"Stealth F1: {metrics['stealth_f1']:.4f} | "
            f"Stealth Prec: {metrics['stealth_prec']:.4f} | "
            f"Stealth Recall: {metrics['stealth_recall']:.4f}"
        )

        print("\nConfusion Matrix (rows=true, cols=pred):")
        cm_df = pd.DataFrame(
            cm,
            index=[f"true_{CLASS_NAMES[i]}" for i in (0, 1, 2)],
            columns=[f"pred_{CLASS_NAMES[i]}" for i in (0, 1, 2)],
        )
        print(cm_df.to_string())
    else:
        counts = pd.Series(preds).value_counts().sort_index().to_dict()
        print("Predicted Class Distribution:", {CLASS_NAMES[k]: v for k, v in counts.items()})

    if args.show > 0:
        print(f"\n=== First {min(args.show, len(df))} Sample Predictions ===")
        rows = []
        for i in range(min(args.show, len(df))):
            row = {
                "sample_id": df.iloc[i]["sample_id"],
                "pred": CLASS_NAMES[int(preds[i])],
                "P(benign)": round(float(probs[i, 0]), 3),
                "P(loud)": round(float(probs[i, 1]), 3),
                "P(stealth)": round(float(probs[i, 2]), 3),
            }
            if "label" in df.columns:
                true_lbl = int(df.iloc[i]["label"])
                row["true"] = CLASS_NAMES[true_lbl]
                row["match"] = "OK" if int(preds[i]) == true_lbl else "MISS"
            rows.append(row)
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
