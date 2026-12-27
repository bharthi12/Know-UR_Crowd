import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("dataset_features.csv")

print("=== 1. Spread (25%, 50%, 75%) of amp_corr_eig_1 per session ===")
print(df.groupby(["session", "label"])["amp_corr_eig_1"].quantile([0.25, 0.5, 0.75]).unstack().round(2))

print("\n=== 2. Spread (25%, 50%, 75%) of amp_motion_mean per session ===")
print(df.groupby(["session", "label"])["amp_motion_mean"].quantile([0.25, 0.5, 0.75]).unstack().round(4))

print("\n=== 3. Minimal 2-Feature Model (amp_corr_eig_1 + amp_motion_mean ONLY) ===")
X = df[["amp_corr_eig_1", "amp_motion_mean"]].values
y = df["label"].values
g = df["session"].values
logo = LeaveOneGroupOut()

for name, clf in [
    ("Logistic Regression", Pipeline([("s", StandardScaler()), ("c", LogisticRegression())])),
    ("Random Forest", RandomForestClassifier(n_estimators=200, max_depth=3, random_state=42)),
]:
    yt, yp, folds = [], [], []
    for tr, te in logo.split(X, y, g):
        clf.fit(X[tr], y[tr])
        p = clf.predict(X[te])
        yt.extend(y[te])
        yp.extend(p)
        folds.append(f"{g[te][0]}={f1_score(y[te], p, average='macro'):.3f}")
    print(f"{name:20s} | Macro F1: {f1_score(yt, yp, average='macro'):.3f} | Acc: {accuracy_score(yt, yp):.3f} | {', '.join(folds)}")
    cm = confusion_matrix(yt, yp, labels=["1person", "empty"])
    print(pd.DataFrame(cm, index=["True:1person", "True:empty"], columns=["Pred:1person", "Pred:empty"]), "\n")