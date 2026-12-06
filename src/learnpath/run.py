from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from . import data as D
from .models import predict_all, rows

BUCKETS = [(0, 5), (5, 20), (20, 50), (50, 10**9)]


def boot_students(R, p1, p2, n=1000, seed=0):
    """Bootstrap over test students of AUC(p2) - AUC(p1)."""
    r = np.random.default_rng(seed); sids = np.unique(R[:, 0]); groups = [np.where(R[:, 0] == s)[0] for s in sids]
    d = []
    for _ in range(n):
        idx = np.concatenate([groups[k] for k in r.integers(0, len(groups), len(groups))])
        d.append(roc_auc_score(R[idx, 7], p2[idx]) - roc_auc_score(R[idx, 7], p1[idx]))
    return [float(np.quantile(d, .025)), float(np.quantile(d, .975))]


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); ap.add_argument("--out", default="results")
    a = ap.parse_args(argv); res = {}
    for name in D.SETS:
        ds = D.load(name, a.data); tr, te = rows(ds["train"]), rows(ds["test"])
        P = predict_all(tr, te); y = te[:, 7]
        r = {"train_students": len(ds["train"]), "test_students": len(ds["test"]), "test_answers": int(len(te)),
             "skills_or_items": int(len(np.unique(np.r_[tr[:, 2], te[:, 2]]))), "correct_rate": float(y.mean()),
             "auc": {m: float(roc_auc_score(y, p)) for m, p in P.items()}, "auc_by_attempt": {}}
        for lo, hi in BUCKETS:
            k = (te[:, 1] >= lo) & (te[:, 1] < hi)
            r["auc_by_attempt"][f"{lo+1}-{hi if hi < 10**9 else ''}"] = {
                "n": int(k.sum()), **{m: float(roc_auc_score(y[k], P[m][k])) for m in ("skill", "pfa", "pfa_student")}}
        r["pfa_student_minus_pfa_ci"] = boot_students(te, P["pfa"], P["pfa_student"])
        r["pfa_minus_skill_ci"] = boot_students(te, P["skill"], P["pfa"])
        res[name] = r; print(name, json.dumps(r, indent=1), flush=True)
    Path(a.out).mkdir(exist_ok=True); Path(a.out, "summary.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
