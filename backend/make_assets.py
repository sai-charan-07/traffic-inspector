"""Builds the small helper files the web app needs (run once after train.py):
   model/pool.csv           3,000 held-out rows used by the simulated live feed and the sample CSV
   model/dataset_stats.json statistics shown on the Dataset page
Usage:  python make_assets.py --data ../data/KDDTrain_.txt"""
import argparse, json, os
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from ids_core import COLS, CAT, ATTACK_MAP, load_kdd

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", default="model"); a = ap.parse_args()
X, y = load_kdd(a.data)
raw = pd.read_csv(a.data, header=None).iloc[:, 41].astype(str).str.strip().str.rstrip(".")
assert len(raw) == len(X) and raw.map(ATTACK_MAP).notna().all()
# SAME split as train.py (seed 42) so the pool is data the model never trained on
_, Xte, _, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
pool = Xte.sample(3000, random_state=1).copy(); pool["truth"] = yte.loc[pool.index].values
pool.to_csv(os.path.join(a.out, "pool.csv"), index=False)

py = lambda v: v.item() if hasattr(v, "item") else v
sel = set(json.load(open(os.path.join(a.out, "selected_features.json"))))
group = lambda i: "Basic connection" if i < 9 else "Content" if i < 22 else "Time-based (2 s window)" if i < 31 else "Host-based (100-connection window)"
names = raw[raw != "normal"].value_counts()
prev = X.sample(12, random_state=3)
stats = {"rows": len(X), "n_features": len(COLS), "classes": {k: int(v) for k, v in y.value_counts().items()},
         "attack_names": [{"name": n, "count": int(c), "category": ATTACK_MAP[n]} for n, c in names.items()],
         "protocols": {k: int(v) for k, v in X.protocol_type.value_counts().items()},
         "services": {k: int(v) for k, v in X.service.value_counts().head(10).items()},
         "bytes_by_class": {c: {"avg_src": round(float(X.src_bytes[y == c].mean()), 1), "avg_dst": round(float(X.dst_bytes[y == c].mean()), 1),
                                "avg_duration": round(float(X.duration[y == c].mean()), 1)} for c in y.unique()},
         "features": [{"name": c, "type": "categorical" if c in CAT else "numeric", "group": group(i), "selected": c in sel} for i, c in enumerate(COLS)],
         "preview": {"columns": COLS + ["label"], "rows": [[py(v) for v in r] + [raw.loc[i]] for i, r in zip(prev.index, prev.values.tolist())]}}
json.dump(stats, open(os.path.join(a.out, "dataset_stats.json"), "w"))
print("pool", pool.shape, "| attack names", len(stats["attack_names"]), "| selected", len(sel))
