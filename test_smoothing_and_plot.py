import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("dataset_features.csv")
y = df["label"].values
groups = df["session"].values
logo = LeaveOneGroupOut()


def eval_features(feat_cols, smooth_k=1):
    """Evaluate Logistic Regression with Leave-One-Session-Out + optional k-window smoothing."""
    X = df[feat_cols].values
    y_true_all, y_pred_all, folds = [], [], []

    for tr, te in logo.split(X, y, groups):
        clf = Pipeline([("s", StandardScaler()), ("c", LogisticRegression())])
        clf.fit(X[tr], y[tr])
        probs = clf.predict_proba(X[te])[:, list(clf.classes_).index("1person")]

        # Apply rolling average ONLY within each contiguous recording file (never across files)
        te_df = df.iloc[te].copy()
        te_df["prob_1p"] = probs
        if smooth_k > 1:
            te_df["prob_smooth"] = (
                te_df.groupby("source_file")["prob_1p"]
                .transform(lambda s: s.rolling(smooth_k, min_periods=1, center=True).mean())
            )
        else:
            te_df["prob_smooth"] = te_df["prob_1p"]

        preds = np.where(te_df["prob_smooth"] >= 0.5, "1person", "empty")
        y_true_all.extend(te_df["label"].values)
        y_pred_all.extend(preds)
        folds.append(f"{groups[te][0]}={f1_score(te_df['label'].values, preds, average='macro'):.3f}")

    mf1 = f1_score(y_true_all, y_pred_all, average="macro")
    acc = accuracy_score(y_true_all, y_pred_all)
    cm = confusion_matrix(y_true_all, y_pred_all, labels=["1person", "empty"])
    return mf1, acc, folds, cm


experiments = [
    ("2 feats (1s raw)", ["amp_corr_eig_1", "amp_motion_mean"], 1),
    ("2 feats + 3s smoothing (k=5)", ["amp_corr_eig_1", "amp_motion_mean"], 5),
    ("2 feats + 5s smoothing (k=9)", ["amp_corr_eig_1", "amp_motion_mean"], 9),
    ("3 feats (+phase_corr_eig_1, 1s)", ["amp_corr_eig_1", "amp_motion_mean", "phase_corr_eig_1"], 1),
    ("3 feats (+phase_corr_eig_1, 3s)", ["amp_corr_eig_1", "amp_motion_mean", "phase_corr_eig_1"], 5),
]

print("=" * 78)
print("TEMPORAL SMOOTHING & PHASE EIGENVALUE EXPERIMENT (Logistic Regression, LOGO)")
print("=" * 78)
for name, cols, k in experiments:
    mf1, acc, folds, cm = eval_features(cols, smooth_k=k)
    print(f"{name:32s} | Macro F1: {mf1:.3f} | Acc: {acc:.3f} | {', '.join(folds)}")
    if k == 5 and len(cols) == 2:
        print("  Confusion Matrix (2 feats + 3s smoothing):")
        print(pd.DataFrame(cm, index=["  True:1person", "  True:empty  "], columns=["Pred:1person", "Pred:empty"]))

# --- Plot the 2D Feature Space & Logistic Regression Decision Boundary ---
X2 = df[["amp_corr_eig_1", "amp_motion_mean"]].values
clf_2d = Pipeline([("s", StandardScaler()), ("c", LogisticRegression())]).fit(X2, y)

fig, ax = plt.subplots(figsize=(8.5, 5.5))
x_min, x_max = X2[:, 0].min() - 2, X2[:, 0].max() + 2
y_min, y_max = 0, X2[:, 1].max() * 1.1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 250), np.linspace(y_min, y_max, 250))
grid_probs = clf_2d.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, list(clf_2d.classes_).index("1person")]
grid_probs = grid_probs.reshape(xx.shape)

ax.contourf(xx, yy, grid_probs, levels=[0, 0.5, 1], alpha=0.14, colors=["#2a9d8f", "#e76f51"])
ax.contour(xx, yy, grid_probs, levels=[0.5], colors=["#102a43"], linestyles="--", linewidths=2)

markers = {"s1": "o", "s2": "s", "s3": "^"}
colors = {"empty": "#1b7837", "1person": "#d95f02"}

for sess in sorted(df["session"].unique()):
    for lbl in ["empty", "1person"]:
        sub = df[(df["session"] == sess) & (df["label"] == lbl)]
        ax.scatter(
            sub["amp_corr_eig_1"], sub["amp_motion_mean"],
            c=colors[lbl], marker=markers[sess], alpha=0.7, s=36,
            edgecolors="white", linewidths=0.4, label=f"{lbl} ({sess})"
        )

ax.set_xlabel("Top Subcarrier Correlation Eigenvalue (amp_corr_eig_1)")
ax.set_ylabel("Mean Amplitude Motion Index (amp_motion_mean)")
ax.set_title("2D CSI Feature Space & Logistic Regression Decision Boundary")
ax.legend(ncol=2, fontsize=8.5, loc="upper left", framealpha=0.92)
ax.grid(alpha=0.25)
plt.tight_layout()
plt.savefig("decision_boundary_2d.png", dpi=150)
print("\nSaved 2D decision boundary plot to 'decision_boundary_2d.png'")