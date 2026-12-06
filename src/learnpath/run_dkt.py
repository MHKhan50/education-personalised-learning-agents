"""DKT on both datasets, three seeds; AUC of each seed and of the seed average, next to PFA + student."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from . import data as D
from .dkt import train_predict


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--save", default=None, help="save seed-0 weights here"); ap.add_argument("--epochs", type=int, default=20)
    a = ap.parse_args(argv)
    base = json.loads(Path(a.out, "summary.json").read_text()) if Path(a.out, "summary.json").exists() else {}
    res = {}
    for name in D.SETS:
        ds = D.load(name, a.data)
        n_q = max(max(s["q"]) for s in ds["train"] + ds["test"]) + 1
        ps, y = [], None
        for seed in range(a.seeds):
            p, y = train_predict(ds["train"], ds["test"], n_q, seed=seed, epochs=a.epochs,
                                  save_to=f"{a.save}/{name}" if a.save and seed == 0 else None)
            ps.append(p); print(f"{name} seed {seed}: AUC {roc_auc_score(y, p):.4f}", flush=True)
        ens = np.mean(ps, 0)
        res[name] = {"seed_auc": [float(roc_auc_score(y, p)) for p in ps], "ensemble_auc": float(roc_auc_score(y, ens)),
                     "n_test_answers": int(len(y)), "pfa_student_auc": base.get(name, {}).get("auc", {}).get("pfa_student")}
        print(name, json.dumps(res[name]), flush=True)
    Path(a.out, "dkt_summary.json" if not a.save else "dkt_summary_saved.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
