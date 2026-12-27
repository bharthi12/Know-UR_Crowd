"""
train_eval.py — Beginner-Friendly, Research-Grade CSI Classifier & Ablation Script
Reads `dataset_features.csv` (from extract_features.py), runs strict session-disjoint
cross-validation, compares 3 ML models, runs an Amplitude/RSSI/Phase ablation study,
saves a confusion matrix image, and exports the trained model to `csi_model.joblib`.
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


def main():
    # =========================================================================
    # 1. LOAD DATASET & CHECK REQUIREMENTS
    # =========================================================================
    if not os.path.exists(DATASET_PATH):
        print(f"[ERROR] '{DATASET_PATH}' not found. Run `python extract_features.py` first.")
        sys.exit(1)

    df = pd.read_csv(DATASET_PATH)

    # Check that we have at least 2 classes (e.g., empty, 1person) and 2+ sessions (s1, s2, s3)
    classes = sorted(df["label"].unique())
    sessions = sorted(df["session"].unique())
    print(f"Loaded {len(df)} windows from '{DATASET_PATH}'")
    print(f"Classes  ({len(classes)}): {classes}")
    print(f"Sessions ({len(sessions)}): {sessions}\n")

    if len(classes) < 2:
        print("[ERROR] Need at least 2 different classes (e.g., 'empty' and '1person').")
        sys.exit(1)
    if len(sessions) < 2:
        print("[ERROR] Need at least 2 separate sessions (e.g., 's1' and 's2') for leak-free testing.")
        sys.exit(1)

    # =========================================================================
    # 2. DEFINE FEATURES (X), LABELS (y), AND GROUPS (session)
    # =========================================================================
    # In supervised ML:
    #   X = input measurements (each row is one 1-second CSI window)
    #   y = ground-truth answer the model learns to predict ("empty" or "1person")
    #   groups = session ID ("s1", "s2", "s3") used to keep sessions strictly separated
    amp_cols = [c for c in df.columns if c.startswith("amp_")]
    rssi_cols = [c for c in df.columns if c.startswith(("rssi_", "snr_"))]
    phase_cols = [c for c in df.columns if c.startswith("phase_")]
    all_feature_cols = amp_cols + rssi_cols + phase_cols

    X_all = df[all_feature_cols].values
    y = df["label"].values
    groups = df["session"].values

    print(
        f"Feature groups -> Amplitude: {len(amp_cols)} | "
        f"RSSI/SNR: {len(rssi_cols)} | Sanitized Phase: {len(phase_cols)} | "
        f"Total: {len(all_feature_cols)}\n"
    )

    # =========================================================================
    # 3. SET UP SESSION-DISJOINT CROSS-VALIDATION (PREVENTING DATA LEAKAGE)
    # =========================================================================
    # Why NOT random train_test_split?
    # Adjacent 1-second windows overlap by 50%. Random splitting puts overlapping
    # windows in both train and test, giving fake ~99% accuracy ("data leakage").
    #
    # LeaveOneGroupOut (LOGO) trains on (s1 + s2) and tests on unseen s3,
    # then trains on (s1 + s3) and tests on s2, then (s2 + s3) -> s1.
    # Every single prediction is made on a session the model has NEVER seen.
    logo = LeaveOneGroupOut()

    # =========================================================================
    # 4. COMPARE 3 STANDARD MODELS USING SCIKIT-LEARN PIPELINES
    # =========================================================================
    # Why Pipeline + StandardScaler?
    # RSSI values are around -60 while amplitude std is around 0.005.
    # Linear models (LogisticRegression) and distance models (SVM) get distorted
    # by huge scale differences. StandardScaler rescales every feature to mean=0, std=1
    # using ONLY the training sessions inside each fold (preventing scaling leakage).
    # Random Forest uses threshold splits on individual features, so it doesn't need scaling.
    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "SVM (RBF Kernel)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=1.0, probability=True, random_state=42)),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=42
        ),
    }

    print("=" * 72)
    print("1. MODEL COMPARISON (Leave-One-Session-Out Cross-Validation)")
    print("=" * 72)

    all_results = {}

    best_model_name = None
    best_f1 = -1.0
    

    for name, template_model in models.items():
        y_true_all, y_pred_all = [], []
        per_session_scores = []

        for train_idx, test_idx in logo.split(X_all, y, groups):
            held_out_session = groups[test_idx][0]
            model = clone(template_model)            # Fresh, untrained copy for this fold
            model.fit(X_all[train_idx], y[train_idx])  # Learn from training sessions ONLY
            preds = model.predict(X_all[test_idx])     # Predict on completely unseen session

            fold_f1 = f1_score(y[test_idx], preds, average="macro")
            per_session_scores.append(f"{held_out_session}={fold_f1:.3f}")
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
    # 5. DETAILED REPORT & CONFUSION MATRIX FOR THE BEST MODEL
    # =========================================================================
    print("\n" + "=" * 72)
    print("2. DETAILED CONFUSION MATRICES — ALL 3 MODELS")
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

    # =========================================================================
    # 6. RESEARCH ABLATION STUDY (WHICH SIGNAL MODALITY MATTERS MOST?)
    # =========================================================================
    # Professors love ablation tables: test one feature group at a time using the
    # same classifier (Random Forest) to measure what RSSI and Phase actually add.
    print("\n" + "=" * 72)
    print("3. FEATURE ABLATION STUDY (Random Forest, Leave-One-Session-Out)")
    print("=" * 72)

    feature_sets = {
        "A. L2-Norm Amplitude Only": amp_cols,
        "B. Amplitude + RSSI/SNR": amp_cols + rssi_cols,
        "C. Amplitude + RSSI/SNR + Phase": all_feature_cols,
    }

    for set_name, cols in feature_sets.items():
        X_sub = df[cols].values
        y_t, y_p = [], []
        for train_idx, test_idx in logo.split(X_sub, y, groups):
            rf = RandomForestClassifier(n_estimators=200, random_state=42)
            rf.fit(X_sub[train_idx], y[train_idx])
            y_t.extend(y[test_idx])
            y_p.extend(rf.predict(X_sub[test_idx]))
        f1 = f1_score(y_t, y_p, average="macro")
        acc = accuracy_score(y_t, y_p)
        print(f"{set_name:34s} ({len(cols):3d} feats) | Macro F1: {f1:.3f} | Acc: {acc:.3f}")

    # =========================================================================
    # 7. INSPECT TOP 10 PHYSICAL FEATURES (RANDOM FOREST FEATURE IMPORTANCE)
    # =========================================================================
    # Refit Random Forest on ALL sessions to inspect which physical CSI features
    # carried the most predictive signal, and save the final model for live use.
    rf_final = RandomForestClassifier(n_estimators=200, random_state=42)
    rf_final.fit(X_all, y)

    importances = pd.Series(rf_final.feature_importances_, index=all_feature_cols)
    print("\n" + "=" * 72)
    print("4. TOP 10 MOST IMPORTANT PHYSICAL FEATURES (Random Forest)")
    print("=" * 72)
    for feat, score in importances.sort_values(ascending=False).head(10).items():
        print(f"  {feat:28s}: {score:.4f}")

    # Save the winning model trained on all sessions so live_predict.py can load it
    final_model = clone(models[best_model_name])
    final_model.fit(X_all, y)
    joblib.dump(
        {
            "model": final_model,
            "model_name": best_model_name,
            "feature_cols": all_feature_cols,
            "classes": classes,
        },
        MODEL_OUT_PATH,
    )
    print(f"\nSaved final trained model ({best_model_name}) to '{MODEL_OUT_PATH}'")


if __name__ == "__main__":
    main()