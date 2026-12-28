"""For a tutor: what each student has mastered, what to practise next, and a short note for parents.

    python -m learnpath.tutor --answers answers.csv --bank questions.csv --student ali [--lang ur-roman]

answers.csv: student,skill,correct (1/0), in the order the answers were given (more columns are ignored)
questions.csv: question_id,skill[,text]

The model is PFA + student from the study (the best non-neural model on both datasets): skill difficulty, the
student's earlier successes and failures on that skill, and on all skills. With 200 or more answers it is fitted
on the tutor's own log; with fewer, skill difficulty comes from the log (smoothed) and the practice effects use
fixed starting values, and the output says so.

Each skill is placed by the predicted chance of answering its next question right:
  0.85 or more  mastered           (review now and then)
  0.60 to 0.85  practise           (the useful zone: hard enough to learn from, easy enough not to discourage)
  below 0.60    teach first        (explain it again before more questions; drilling a skill the student cannot do
                                    yet mostly produces wrong answers)
The plan fills the session from the practise zone, closest to 0.70 first, and adds one review of a mastered skill.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from typing import Dict, List, Tuple

DEFAULT = {"succ": 0.25, "fail": -0.15, "S": 0.03, "F": -0.03}
NOTE = {
    "en": {"head": "Progress note for {s}", "mastered": "Doing well in", "practise": "Practising", "teach":
           "Needs to go over again with the tutor", "next": "Next session", "none": "nothing yet"},
    "ur-roman": {"head": "{s} ki progress", "mastered": "In mein achha kar rahe hain", "practise": "In ki practice "
                 "jari hai", "teach": "Tutor ke saath dobara samajhna hai", "next": "Agli class", "none": "abhi kuch nahi"},
}


def logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def read_answers(path) -> List[Tuple[str, str, int]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return [(r["student"].strip(), r["skill"].strip(), 1 if str(r["correct"]).strip() in ("1", "true", "True",
                 "yes") else 0) for r in csv.DictReader(fh)]


def history(ans):
    """Yields (student, skill, succ_skill, fail_skill, S, F, correct) with the counts known before each answer."""
    succ, fail, S, F = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(int)
    for st, sk, a in ans:
        yield st, sk, succ[st, sk], fail[st, sk], S[st], F[st], a
        if a:
            succ[st, sk] += 1
            S[st] += 1
        else:
            fail[st, sk] += 1
            F[st] += 1


class Model:
    def __init__(self, ans: List[Tuple[str, str, int]], min_fit: int = 200):
        tot, ok = defaultdict(int), defaultdict(int)
        for _, sk, a in ans:
            tot[sk] += 1
            ok[sk] += a
        g = (sum(ok.values()) + 1) / (sum(tot.values()) + 2)
        self.base = {sk: logit((ok[sk] + 5 * g) / (tot[sk] + 5)) for sk in tot}   # smoothed towards the class rate
        self.global_logit = logit(g)
        self.w, self.fitted = dict(DEFAULT), False
        if len(ans) >= min_fit:
            self._fit(ans)
        self.ans = ans

    def _fit(self, ans):
        import numpy as np
        from sklearn.linear_model import LogisticRegression

        H = list(history(ans))
        X = np.array([[math.log1p(s), math.log1p(f), math.log1p(S), math.log1p(F)] for _, _, s, f, S, F, _ in H])
        off = np.array([self.base[sk] for _, sk, *_ in H])
        y = np.array([a for *_, a in H])
        if len(set(y)) < 2:
            return
        m = LogisticRegression(C=1.0).fit(np.column_stack([X, off]), y)
        c = m.coef_[0]
        self.w = {"succ": c[0], "fail": c[1], "S": c[2], "F": c[3], "base": c[4], "b": m.intercept_[0]}
        self.fitted = True

    def p(self, student: str, skill: str) -> float:
        s = f = S = F = 0
        for st, sk, a in self.ans:
            if st != student:
                continue
            S, F = S + a, F + (1 - a)
            if sk == skill:
                s, f = s + a, f + (1 - a)
        base = self.base.get(skill, self.global_logit)
        if self.fitted:
            w = self.w
            z = w["b"] + w["base"] * base + w["succ"] * math.log1p(s) + w["fail"] * math.log1p(f) + \
                w["S"] * math.log1p(S) + w["F"] * math.log1p(F)
        else:
            w = self.w
            z = base + w["succ"] * s + w["fail"] * f + w["S"] * min(S, 30) + w["F"] * min(F, 30)
        return 1 / (1 + math.exp(-z))


def zone(p: float) -> str:
    return "mastered" if p >= 0.85 else "practise" if p >= 0.60 else "teach"


def plan(model: Model, student: str, bank: List[Dict], n: int = 8) -> Dict:
    skills = sorted({q["skill"] for q in bank})
    seen = {(st, sk) for st, sk, _ in model.ans}
    seen_q = set()
    status = {sk: model.p(student, sk) for sk in skills}
    zones = defaultdict(list)
    for sk, p in sorted(status.items(), key=lambda x: x[1]):
        zones[zone(p)].append((sk, round(p, 2)))
    order = sorted(zones["practise"], key=lambda x: abs(x[1] - 0.70))
    picks: List[Dict] = []
    by_skill = defaultdict(list)
    for q in bank:
        by_skill[q["skill"]].append(q)
    i = 0
    while order and len(picks) < n - (1 if zones["mastered"] else 0) and i < 10 * n:
        sk = order[i % len(order)][0]
        pool = [q for q in by_skill[sk] if q["question_id"] not in seen_q]
        if pool:
            seen_q.add(pool[0]["question_id"])
            picks.append({**pool[0], "p_correct": status[sk], "why": "practise"})
        i += 1
    if zones["mastered"]:
        oldest = min(zones["mastered"], key=lambda x: (student, x[0]) in seen)[0]
        pool = [q for q in by_skill[oldest] if q["question_id"] not in seen_q]
        if pool:
            picks.append({**pool[0], "p_correct": status[oldest], "why": "review"})
    return {"student": student, "model": "PFA + student, fitted on this log" if model.fitted else
            "PFA + student with starting values (fewer than 200 answers in the log)",
            "zones": dict(zones), "next": picks}


def note(pl: Dict, lang: str = "en") -> str:
    t = NOTE[lang]
    nm = lambda z: ", ".join(s for s, _ in pl["zones"].get(z, [])) or t["none"]  # noqa: E731
    return "\n".join([t["head"].format(s=pl["student"]), f"- {t['mastered']}: {nm('mastered')}",
                      f"- {t['practise']}: {nm('practise')}", f"- {t['teach']}: {nm('teach')}",
                      f"- {t['next']}: " + (", ".join(sorted({q['skill'] for q in pl['next']})) or t["none"])])


def main(argv=None):
    ap = argparse.ArgumentParser(prog="learnpath.tutor")
    ap.add_argument("--answers", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--student", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--lang", default="en", choices=list(NOTE))
    a = ap.parse_args(argv)
    with open(a.bank, newline="", encoding="utf-8") as fh:
        bank = [{k: (v or "").strip() for k, v in r.items()} for r in csv.DictReader(fh)]
    pl = plan(Model(read_answers(a.answers)), a.student, bank, a.n)
    print(f"Model: {pl['model']}\n")
    for z in ("teach", "practise", "mastered"):
        print(f"{z:>9}: " + ", ".join(f"{s} ({p:.2f})" for s, p in pl["zones"].get(z, [])))
    print("\nNext questions:")
    for q in pl["next"]:
        print(f"  {q['question_id']:<10} {q['skill']:<22} p={q['p_correct']:.2f} {q['why']}  {q.get('text', '')}")
    print("\n" + note(pl, a.lang))
    return pl


if __name__ == "__main__":
    main()
