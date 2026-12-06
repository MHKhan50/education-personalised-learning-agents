"""Next-answer predictors, from no personalisation to per-student.
  global     overall correct rate
  skill      correct rate of the skill (item difficulty)
  student    the student's own running correct rate (smoothed towards the global rate)
  pfa        Performance Factors Analysis (Pavlik, Cen and Koedinger, 2009): skill difficulty plus skill-specific
             counts of earlier successes and failures
  pfa_student  PFA plus the student's counts of earlier successes and failures on all skills (general ability)"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression


def rows(students: List[Dict]):
    """One row per answer, with the history known before it."""
    out = []
    for sid, s in enumerate(students):
        succ: Dict[int, int] = {}; fail: Dict[int, int] = {}; S = F = 0
        for k, (q, a) in enumerate(zip(s["q"], s["a"])):
            out.append((sid, k, q, succ.get(q, 0), fail.get(q, 0), S, F, a))
            if a: succ[q] = succ.get(q, 0) + 1; S += 1
            else: fail[q] = fail.get(q, 0) + 1; F += 1
    return np.array(out, dtype=np.int64)


def design(R: np.ndarray, n_q: int, student: bool):
    n = len(R); i = np.arange(n); q = R[:, 2]
    oh = lambda v: csr_matrix((v.astype(float), (i, q)), shape=(n, n_q))
    parts = [oh(np.ones(n)), oh(np.log1p(R[:, 3])), oh(np.log1p(R[:, 4]))]
    if student:
        parts.append(csr_matrix(np.c_[np.log1p(R[:, 5]), np.log1p(R[:, 6]),
                                      (R[:, 5] + 1) / (R[:, 5] + R[:, 6] + 2)]))
    return hstack(parts).tocsr()


def predict_all(tr: np.ndarray, te: np.ndarray) -> Dict[str, np.ndarray]:
    y = tr[:, 7]; g = y.mean(); n_q = int(max(tr[:, 2].max(), te[:, 2].max())) + 1
    cnt = np.bincount(tr[:, 2], minlength=n_q); pos = np.bincount(tr[:, 2], weights=y, minlength=n_q)
    skill = (pos + 5 * g) / (cnt + 5)
    out = {"global": np.full(len(te), g), "skill": skill[te[:, 2]],
           "student": (te[:, 5] + 5 * g) / (te[:, 5] + te[:, 6] + 5)}
    for name, st in (("pfa", False), ("pfa_student", True)):
        m = LogisticRegression(C=1.0, max_iter=3000, solver="lbfgs").fit(design(tr, n_q, st), y)
        out[name] = m.predict_proba(design(te, n_q, st))[:, 1]
    return out
