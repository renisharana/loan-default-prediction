"""Re-run the notebook's final model and export web/data.json for the interactive walkthrough.

Usage: python scripts/export_web_data.py data/hmeq.csv web/data.json
"""
import json, sys
import numpy as np, pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import recall_score, precision_score, roc_auc_score, make_scorer, roc_curve
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_sample_weight

df = pd.read_csv(sys.argv[1])
raw = df.copy()
cont = ["LOAN", "MORTDUE", "VALUE", "YOJ", "CLAGE", "CLNO", "DEBTINC"]
d = df.copy()
for c in cont:
    q1, q3 = d[c].quantile(.25), d[c].quantile(.75); i = q3 - q1
    d[c] = d[c].clip(q1 - 1.5 * i, q3 + 1.5 * i)
num = [c for c in d.select_dtypes(include=np.number).columns if c != "BAD"]
for c in num: d[c] = d[c].fillna(d[c].median())
for c in d.select_dtypes(include="object").columns: d[c] = d[c].fillna(d[c].mode()[0])
X = pd.get_dummies(d.drop("BAD", axis=1), drop_first=True); y = d["BAD"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.30, random_state=1, stratify=y)
grid = {"n_estimators": [100, 150, 200], "learning_rate": [.03, .05, .1], "max_depth": [2, 3, 4], "min_samples_leaf": [5, 10, 20], "subsample": [.8, 1.0]}
rs = RandomizedSearchCV(GradientBoostingClassifier(random_state=1), grid, n_iter=12, scoring=make_scorer(recall_score, pos_label=1),
                        cv=StratifiedKFold(3, shuffle=True, random_state=1), random_state=1, n_jobs=1)
rs.fit(Xtr, ytr, sample_weight=compute_sample_weight("balanced", ytr))
gb = rs.best_estimator_
p = gb.predict_proba(Xte)[:, 1]; pred = (p >= .5).astype(int)
print("best", rs.best_params_)
print("recall", recall_score(yte, pred), "precision", precision_score(yte, pred), "auc", roc_auc_score(yte, p), "caught", int(((pred == 1) & (yte == 1)).sum()), "of", int(yte.sum()))
fpr, tpr, _ = roc_curve(yte, p)
imp = sorted(zip(X.columns, gb.feature_importances_), key=lambda t: -t[1])
seg = lambda col, bins, labels: [[l, int(n), round(float(r), 4)] for l, (n, r) in zip(labels, raw.assign(b=pd.cut(raw[col], bins, labels=labels)).groupby("b", observed=False)["BAD"].agg(["size", "mean"]).values)]
out = {
    "n": int(len(raw)), "defaults": int(raw["BAD"].sum()), "test_n": int(len(yte)), "test_defaults": int(yte.sum()),
    "missing": {c: round(float(raw[c].isna().mean()), 4) for c in raw.columns if raw[c].isna().any()},
    "debtinc_missing_default": round(float(raw.loc[raw.DEBTINC.isna(), "BAD"].mean()), 4),
    "debtinc_present_default": round(float(raw.loc[raw.DEBTINC.notna(), "BAD"].mean()), 4),
    "by_delinq": seg("DELINQ", [-1, 0, 1, 2, 100], ["0", "1", "2", "3+"]),
    "by_debtinc": seg("DEBTINC", [0, 25, 35, 45, 1000], ["Under 25%", "25–35%", "35–45%", "Over 45%"]),
    "test": [[round(float(a), 4), int(b)] for a, b in zip(p, yte)],
    "roc": [[round(float(a), 4), round(float(b), 4)] for a, b in zip(fpr, tpr)][::max(1, len(fpr) // 200)],
    "importance": [[c, round(float(v), 4)] for c, v in imp[:8]],
    "best_params": rs.best_params_,
}
json.dump(out, open(sys.argv[2], "w"), separators=(",", ":"))
