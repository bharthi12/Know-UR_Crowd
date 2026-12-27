import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("dataset_features.csv")
y = df["label"].values
groups = df["session"].values
logo = LeaveOneGroupOut()

# 1. Inspect raw physical separation across every (session, label) pair
print("=" * 72)
print("1. PER-SESSION PHYSICAL SIGNAL SUMMARY (Medians)")
print("=" * 72)
check_cols = ["amp_motion_mean", "phase_motion_mean", "rssi_mean", "rssi_std", "amp_corr_eig_1"]
print(df.groupby(["session", "label"])[check_cols].median().round(4).to_string())

# 2. Test ONLY compact motion/variance features (drop the 51 static amp_sc_mean_* columns)
summary_cols = [
    "amp_motion_mean", "amp_motion_max", "amp_motion_iqr_mean", "amp_diff_mean",
    "amp_corr_eig_1", "amp_corr_eig_2", "amp_corr_eig_3",
    "rssi_std", "rssi_iqr",
    "phase_motion_mean", "phase_motion_max", "phase_diff_mean",
]
avail = [c for c in summary_cols if c in df.columns]
X_compact = df[avail].values

print("\n" + "=" * 72)
print(f"2. COMPACT MOTION-ONLY FEATURES ({len(avail)} feats, NO static subcarrier means)")
print("=" * 72)
for name, clf in [
    ("Logistic Regression", Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))])),
    ("Random Forest", RandomForestClassifier(n_estimators=200, max_depth=4, random_state=42)),
]:
    yt, yp, folds = [], [], []
    for tr, te in logo.split(X_compact, y, groups):
        clf.fit(X_compact[tr], y[tr])
        p = clf.predict(X_compact[te])
        yt.extend(y[te])
        yp.extend(p)
        folds.append(f"{groups[te][0]}={f1_score(y[te], p, average='macro'):.3f}")
    print(f"{name:20s} | Macro F1: {f1_score(yt, yp, average='macro'):.3f} | Acc: {accuracy_score(yt, yp):.3f} | {', '.join(folds)}")

# 3. Single-feature check: can amp_motion_mean alone separate empty vs 1person?
print("\n" + "=" * 72)
print("3. SINGLE-FEATURE CHECK (amp_motion_mean only)")
print("=" * 72)
X_1 = df[["amp_motion_mean"]].values
yt, yp = [], []
for tr, te in logo.split(X_1, y, groups):
    clf = LogisticRegression().fit(X_1[tr], y[tr])
    yt.extend(y[te])
    yp.extend(clf.predict(X_1[te]))
print(f"amp_motion_mean only | Macro F1: {f1_score(yt, yp, average='macro'):.3f} | Acc: {accuracy_score(yt, yp):.3f}")

# 4. Contrast against a leaky random split (to see what overfitting looks like)
all_feats = [c for c in df.columns if c.startswith(("amp_", "rssi_", "snr_", "phase_"))]
X_tr, X_te, y_tr, y_te = train_test_split(df[all_feats].values, y, test_size=0.3, random_state=42, stratify=y)
rf_leak = RandomForestClassifier(n_estimators=200, random_state=42).fit(X_tr, y_tr)
print("\n" + "=" * 72)
print("4. LEAKY RANDOM 70/30 SPLIT (For comparison only — NOT valid evaluation)")
print("=" * 72)
print(f"Random Forest (random split) | Acc: {accuracy_score(y_te, rf_leak.predict(X_te)):.3f}")