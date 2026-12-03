"""Train the IDS. Pipeline follows the paper: mean normalisation -> MVO feature selection -> classifier.
Usage:  python train.py --data ../KDDTrain_.txt"""
import argparse, json, os, time
import numpy as np, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, matthews_corrcoef,
                             classification_report, confusion_matrix)
from ids_core import COLS, load_kdd, Preprocessor, IDSModel

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", default="model")
ap.add_argument("--pop", type=int, default=10)      # number of "universes"
ap.add_argument("--iters", type=int, default=15)    # MVO iterations
ap.add_argument("--trees", type=int, default=60)
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
os.makedirs(a.out, exist_ok=True)

X, y = load_kdd(a.data)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=a.seed)
Xtr, Xte, ytr, yte = [d.reset_index(drop=True) for d in (Xtr, Xte, ytr, yte)]
print(f"rows: train={len(Xtr)} test={len(Xte)}")
pre = Preprocessor().fit(Xtr)                      # fit on TRAIN only -> no leakage
Etr = pre.transform(Xtr)

# ---------- MVO feature selection (paper Eqs. 2-7), over the 41 original columns ----------
sub_a, sub_b, ya, yb = train_test_split(np.arange(len(Xtr)), ytr.values, train_size=8000, test_size=4000,
                                        stratify=ytr.values, random_state=a.seed)
ALPHA = 0.9                                        # paper: alpha = 0.9


def fitness(mask):
    cols = [c for c, m in zip(COLS, mask) if m]
    if not cols:
        return 1.0
    idx = sorted(i for c in cols for i in pre.groups_[c])
    clf = RandomForestClassifier(20, max_depth=12, n_jobs=-1, random_state=0).fit(Etr[sub_a][:, idx], ya)
    err = 1 - accuracy_score(yb, clf.predict(Etr[sub_b][:, idx]))
    return ALPHA * err + (1 - ALPHA) * len(cols) / len(COLS)   # Eq. 7


D, N, L = len(COLS), a.pop, a.iters
U = rng.random((N, D)); U[0] = 1.0                 # universe 0 = "use all features"
cost = np.array([fitness(u > 0.5) for u in U])
best, best_cost = U[cost.argmin()].copy(), cost.min()
t0 = time.time()
for l in range(1, L + 1):
    WEP = 0.2 + l * (1 - 0.2) / L                  # Eq. 5
    TDR = 1 - (l ** (1 / 6)) / (L ** (1 / 6))      # Eq. 6
    order = np.argsort(cost); U, cost = U[order], cost[order]
    nic = (cost - cost.min()) / (np.ptp(cost) + 1e-12)        # normalised inflation (0 = best)
    w = (1 - nic) + 1e-6; w /= w.sum()                        # roulette weights for white holes
    for i in range(N):
        for j in range(D):
            if rng.random() < nic[i]:                         # black/white hole exchange (Eq. 3)
                U[i, j] = U[rng.choice(N, p=w), j]
            if rng.random() < WEP:                            # wormhole toward best (Eq. 4)
                step = TDR * rng.random()
                U[i, j] = best[j] + step if rng.random() < 0.5 else best[j] - step
    U = np.clip(U, 0, 1)
    cost = np.array([fitness(u > 0.5) for u in U])
    if cost.min() < best_cost:
        best, best_cost = U[cost.argmin()].copy(), cost.min()
    print(f"MVO iter {l}/{L}  best fitness={best_cost:.4f}  features={(best > 0.5).sum()}  ({time.time()-t0:.0f}s)")
selected = [c for c, m in zip(COLS, best > 0.5) if m]
print("Selected", len(selected), "of", D, "features:", selected)

# ---------- final classifier on the selected features ----------
Ref = Xtr.sample(min(5000, len(Xtr)), random_state=0)
sel_idx = sorted(i for c in selected for i in pre.groups_[c])
clf = RandomForestClassifier(a.trees, min_samples_leaf=2, class_weight="balanced_subsample",
                             n_jobs=-1, random_state=a.seed).fit(Etr[:, sel_idx], ytr)
model = IDSModel(pre, clf, selected, Ref)

# ---------- honest evaluation on the 20% hold-out ----------
labels, p_att, _ = model.predict(Xte)
yt_bin, yp_bin = (yte != "normal").astype(int), (labels != "normal").astype(int)
pr, rc, f1, _ = precision_recall_fscore_support(yt_bin, yp_bin, average="binary")
imp = sorted(zip(clf.feature_importances_, [pre.feature_names_[i] for i in model.sel_idx]), reverse=True)[:10]
metrics = {"split": "random 80/20 hold-out of KDDTrain+ (125,973 rows)", "rows_train": len(Xtr), "rows_test": len(Xte),
           "binary": {"accuracy": accuracy_score(yt_bin, yp_bin), "precision": pr, "recall": rc, "f1": f1,
                      "mcc": matthews_corrcoef(yt_bin, yp_bin)},
           "multiclass_accuracy": accuracy_score(yte, labels),
           "per_class": classification_report(yte, labels, output_dict=True, zero_division=0),
           "classes": model.classes, "confusion_matrix": confusion_matrix(yte, labels, labels=model.classes).tolist(),
           "selected_features": selected, "n_selected": len(selected), "n_total": D,
           "top_encoded_features": [{"name": n, "importance": float(v)} for v, n in imp]}
print(json.dumps(metrics["binary"], indent=1)); print(classification_report(yte, labels, zero_division=0))


def clean(v):
    return v if isinstance(v, str) else (int(v) if float(v).is_integer() else float(v))


samples = {}  # a few example rows for the "Try a sample" buttons (from the hold-out set)
for cls in model.classes:
    pick = np.where((yte == cls).values & (labels == cls))[0]
    if len(pick):
        samples[cls] = [clean(v) for v in Xte.iloc[pick[0]].tolist()]
joblib.dump(model, os.path.join(a.out, "ids_model.joblib"), compress=3)
json.dump(metrics, open(os.path.join(a.out, "metrics.json"), "w"), indent=1, default=float)
json.dump(samples, open(os.path.join(a.out, "samples.json"), "w"))
json.dump(selected, open(os.path.join(a.out, "selected_features.json"), "w"))
print("saved to", a.out, "| model MB:", round(os.path.getsize(os.path.join(a.out, "ids_model.joblib")) / 1e6, 1))
