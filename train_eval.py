"""
train_eval.py — Drift-Invariant CSI Classifier, Side-by-Side Confusion Matrices & Ablation Study
Evaluates 3 ML models using Leave-One-Session-Out CV on 25 environment-invariant dynamic/eigenvalue
features, compares them against the naive 182-feature set in the ablation table, and saves the
winning model to `csi_model.joblib`.
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

DATASET_PATH = "dataset_features.csv"
MODEL_OUT_PATH = "csi_model.joblib"
CM_PLOT_PATH = "confusion_matrix.png"

# 25 Drift-Invariant Dynamic & Eigenvalue Features (NO static amp_sc_mean_* or rssi_mean)
DYNAMIC_AMP_COLS = [
    "amp_motion_mean", "amp_motion_max", "amp_motion_iqr_mean",
    "amp_spatial_std_mean", "amp_diff_mean",
    "amp_corr_eig_1", "amp_corr_eig_2", "amp_corr_eig_3",
    "amp_corr_eig_4", "amp_corr_eig_5",
    "amp_cov_eig_1", "amp_cov_eig_2", "amp_cov_eig_3",
]
DYNAMIC_RSSI_COLS = ["rssi_std", "rssi_iqr", "snr_std"]
DYNAMIC_PHASE_COLS = [
    "phase_motion_mean", "phase_motion_max", "phase_motion_iqr_mean",
    "phase_diff_mean",
    "phase_corr_eig_1", "phase_corr_eig_2", "phase_corr_eig_3",
    "phase_corr_eig_4", "phase_corr_eig_5",
]


def main():
    if not os.path.exists(DATASET_PATH):
        print(f"[ERROR] '{DATASET_PATH}' not found. Run `python extract_features.py` first.")
        sys.exit(1)

    df = pd.read_csv(DATASET_PATH)
    classes = sorted(df["label"].unique())
    sessions = sorted(df["session"].unique())
    print(f"Loaded {len(df)} windows | Classes: {classes} | Sessions: {sessions}\n")

    if len(classes) < 2 or len(sessions) < 2:
        print("[ERROR] Need at least 2 classes and 2 separate sessions.")
        sys.exit(1)

    dyn_amp = [c for c in DYNAMIC_AMP_COLS if c in df.columns]
    dyn_rssi = [c for c in DYNAMIC_RSSI_COLS if c in df.columns]
    dyn_phase = [c for c in DYNAMIC_PHASE_COLS if c in df.columns]
    dyn_all = dyn_amp + dyn_rssi + dyn_phase

    all_182_cols = [c for c in df.columns if c.startswith(("amp_", "rssi_", "snr_", "phase_"))]

    X_dyn = df[dyn_all].values
    y = df["label"].values
    groups = df["session"].values
    logo = LeaveOneGroupOut()

    print(
        f"Drift-Invariant Feature Set -> Dynamic Amp: {len(dyn_amp)} | "
        f"Dynamic RSSI/SNR: {len(dyn_rssi)} | Dynamic Phase: {len(dyn_phase)} | "
        f"Total: {len(dyn_all)} (dropped {len(all_182_cols) - len(dyn_all)} static/per-SC cols)\n"
    )

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "SVM (RBF Kernel)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=1.0, random_state=42)),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=5, random_state=42
        ),
    }

    # =========================================================================
    # 1. MODEL COMPARISON ON 25 DRIFT-INVARIANT FEATURES
    # =========================================================================
    print("=" * 72)
    print("1. MODEL COMPARISON — 25 DRIFT-INVARIANT FEATURES (Leave-One-Session-Out)")
    print("=" * 72)

    all_results = {}
    best_model_name = None
    best_f1 = -1.0

    for name, template_model in models.items():
        y_true_all, y_pred_all = [], []
        per_session_scores = []

        for train_idx, test_idx in logo.split(X_dyn, y, groups):
            held_out = groups[test_idx][0]
            model = clone(template_model)
            model.fit(X_dyn[train_idx], y[train_idx])
            preds = model.predict(X_dyn[test_idx])

            fold_f1 = f1_score(y[test_idx], preds, average="macro")
            per_session_scores.append(f"{held_out}={fold_f1:.3f}")
            y_true_all.extend(y[test_idx])
            y_pred_all.extend(preds)

        macro_f1 = f1_score(y_true_all, y_pred_all, average="macro")
        acc = accuracy_score(y_true_all, y_pred_all)
        all_results[name] = {
            "y_true": y_true_all,
            "y_pred": y_pred_all,
            "f1": macro_f1,
            "acc": acc,
        }
        print(
            f"{name:20s} | Macro F1: {macro_f1:.3f} | Acc: {acc:.3f} | "
            f"Folds: {', '.join(per_session_scores)}"
        )

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_model_name = name

    # =========================================================================
    # 2. SIDE-BY-SIDE CONFUSION MATRICES FOR ALL 3 MODELS
    # =========================================================================
    print("\n" + "=" * 72)
    print("2. CONFUSION MATRICES — ALL 3 MODELS")
    print("=" * 72)

    fig, axes = plt.subplots(1, len(all_results), figsize=(14, 4.3))
    for ax, (name, res) in zip(axes, all_results.items()):
        cm = confusion_matrix(res["y_true"], res["y_pred"], labels=classes)
        print(f"\n--- {name} (Macro F1 = {res['f1']:.3f}, Acc = {res['acc']:.3f}) ---")
        print(
            pd.DataFrame(
                cm,
                index=[f"True:{c}" for c in classes],
                columns=[f"Pred:{c}" for c in classes],
            )
        )
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
        disp.plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"{name}\nMacro F1 = {res['f1']:.3f}")

    plt.tight_layout()
    plt.savefig(CM_PLOT_PATH, dpi=150)
    print(f"\nSaved all 3 confusion matrices side-by-side to '{CM_PLOT_PATH}'")

    print(f"\nDetailed Report — Best Model ({best_model_name}):")
    print(
        classification_report(
            all_results[best_model_name]["y_true"],
            all_results[best_model_name]["y_pred"],
            digits=3,
        )
    )

    # =========================================================================
    # 3. RESEARCH ABLATION STUDY (NAIVE 182 STATIC+DYN vs DRIFT-INVARIANT SETS)
    # =========================================================================
    print("=" * 72)
    print("3. FEATURE ABLATION STUDY (Random Forest, Leave-One-Session-Out)")
    print("=" * 72)

    ablation_sets = {
        "0. Naive Full Set (incl. static means)": all_182_cols,
        "A. Dynamic Amplitude & Eigenvalues": dyn_amp,
        "B. Dynamic Amp + RSSI/SNR Std": dyn_amp + dyn_rssi,
        "C. Dynamic Amp + RSSI/SNR + Phase": dyn_all,
    }

    for set_name, cols in ablation_sets.items():
        X_sub = df[cols].values
        y_t, y_p = [], []
        for train_idx, test_idx in logo.split(X_sub, y, groups):
            rf = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42)
            rf.fit(X_sub[train_idx], y[train_idx])
            y_t.extend(y[test_idx])
            y_p.extend(rf.predict(X_sub[test_idx]))
        f1 = f1_score(y_t, y_p, average="macro")
        acc = accuracy_score(y_t, y_p)
        print(f"{set_name:40s} ({len(cols):3d} feats) | Macro F1: {f1:.3f} | Acc: {acc:.3f}")

    # =========================================================================
    # 4. TOP 10 MOST IMPORTANT DRIFT-INVARIANT FEATURES & SAVE MODEL
    # =========================================================================
    rf_final = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42)
    rf_final.fit(X_dyn, y)
    importances = pd.Series(rf_final.feature_importances_, index=dyn_all)

    print("\n" + "=" * 72)
    print("4. TOP 10 MOST IMPORTANT DRIFT-INVARIANT FEATURES (Random Forest)")
    print("=" * 72)
    for feat, score in importances.sort_values(ascending=False).head(10).items():
        print(f"  {feat:28s}: {score:.4f}")

    final_model = clone(models[best_model_name])
    final_model.fit(X_dyn, y)
    joblib.dump(
        {
            "model": final_model,
            "model_name": best_model_name,
            "feature_cols": dyn_all,
            "classes": classes,
        },
        MODEL_OUT_PATH,
    )
    print(f"\nSaved final drift-invariant model ({best_model_name}) to '{MODEL_OUT_PATH}'")


if __name__ == "__main__":
    main()