"""Classroom tools around the tutor model: when to review each skill (spaced repetition), a first short quiz for a
new student, topic lists for SQA National 5 Computing Science and Pakistan's Matric/FSc mathematics and physics,
auto-checked Python exercises, generated practice questions with hints for common mistakes, mock tests, weak topics,
a weekly plan, a parent report, a class dashboard, who needs help, homework, a warning for students with little
data, and names hidden in anything shared. Runs offline; nothing is sent anywhere.
"""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
import sys
import tempfile
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from .tutor import Model, zone

BLUE, YELLOW, GREEN, RED = "#1F5AA6", "#F2B705", "#5BAE5B", "#D62828"

TOPICS = {
    "sqa_n5_computing": {
        "Software design and development": ["development methodologies", "analysis", "design (structure diagrams, "
                                            "flowcharts, pseudocode)", "data types and structures", "variables",
                                            "selection (if)", "loops", "arrays", "predefined functions",
                                            "standard algorithms (input validation, running total, traversing an "
                                            "array)", "testing", "error types", "evaluation"],
        "Computer systems": ["data representation (binary, integers, real numbers, characters)", "vector and bitmap "
                             "graphics", "instructions and machine code", "computer architecture", "environmental "
                             "impact", "security precautions"],
        "Database design and development": ["analysis", "design (entities, attributes, relationships)",
                                            "implementation (SQL)", "testing", "evaluation"],
        "Web design and development": ["analysis", "design (wireframes, navigation)", "HTML", "CSS", "JavaScript",
                                       "testing", "evaluation"],
    },
    "pk_matric_maths": {"Algebra": ["quadratic equations", "theory of quadratic equations", "variations",
                                    "partial fractions", "sets and functions"],
                        "Geometry": ["basic statistics", "trigonometry", "chords of a circle", "tangent to a circle",
                                     "angle in a segment of a circle"]},
    "pk_matric_physics": {"Mechanics": ["physical quantities and measurement", "kinematics", "dynamics",
                                        "turning effect of forces", "gravitation", "work and energy",
                                        "properties of matter", "thermal properties of matter"],
                          "Waves and electricity": ["simple harmonic motion and waves", "sound", "geometrical "
                                                    "optics", "electrostatics", "current electricity",
                                                    "electromagnetism", "basic electronics"]},
    "pk_fsc_maths": {"Part 1": ["number systems", "sets, functions and groups", "matrices and determinants",
                                "quadratic equations", "partial fractions", "sequences and series",
                                "permutation, combination and probability", "mathematical induction and binomial "
                                "theorem", "trigonometric functions"],
                     "Part 2": ["functions and limits", "differentiation", "integration", "analytic geometry",
                                "linear inequalities", "conic sections", "vectors"]},
    "pk_fsc_physics": {"Part 1": ["measurements", "vectors and equilibrium", "motion and force", "work and energy",
                                  "circular motion", "fluid dynamics", "oscillations", "waves", "physical optics",
                                  "thermodynamics"],
                       "Part 2": ["electrostatics", "current electricity", "electromagnetism", "electromagnetic "
                                  "induction", "alternating current", "physics of solids", "electronics",
                                  "dawn of modern physics", "atomic spectra", "nuclear physics"]},
}


def topics(syllabus: str) -> List[str]:
    return [t for area in TOPICS[syllabus].values() for t in area]


# ---- spaced repetition (SM-2 style) ----
def review_schedule(log: List[Tuple[str, str, int, str]], today: Optional[date] = None) -> List[Dict]:
    """log: (student, skill, correct 1/0, date YYYY-MM-DD). Each right answer stretches the gap (1, 3, then x ease),
    a wrong one resets it to one day. Returns what is due, most overdue first."""
    today = today or date.today()
    state = {}
    for st, sk, ok, d in sorted(log, key=lambda r: r[3]):
        s = state.get((st, sk), {"gap": 0, "ease": 2.5, "reps": 0, "last": None})
        day = date.fromisoformat(d)
        if ok:
            s["reps"] += 1
            s["gap"] = 1 if s["reps"] == 1 else 3 if s["reps"] == 2 else round(s["gap"] * s["ease"])
            s["ease"] = min(3.0, s["ease"] + 0.1)
        else:
            s["reps"], s["gap"], s["ease"] = 0, 1, max(1.3, s["ease"] - 0.2)
        s["last"] = day
        state[(st, sk)] = s
    out = []
    for (st, sk), s in state.items():
        due = s["last"] + timedelta(days=s["gap"])
        out.append({"student": st, "skill": sk, "due": due.isoformat(), "overdue_days": (today - due).days,
                    "gap_days": s["gap"]})
    return sorted([r for r in out if r["overdue_days"] >= 0], key=lambda r: -r["overdue_days"])


# ---- cold start ----
def first_quiz(bank: List[Dict], per_skill: int = 1, max_questions: int = 10, seed: int = 0) -> List[Dict]:
    """A new student's first questions: one per skill, spread across the syllabus, so the model has something to go
    on after ten minutes."""
    by = defaultdict(list)
    for q in bank:
        by[q["skill"]].append(q)
    rng = random.Random(seed)
    skills = sorted(by)
    step = max(1, len(skills) // max_questions) if len(skills) > max_questions else 1
    chosen = []
    for sk in skills[::step][:max_questions]:
        chosen += rng.sample(by[sk], min(per_skill, len(by[sk])))
    return chosen


# ---- generated practice with hints for common mistakes ----
def binary_question(rng: random.Random) -> Dict:
    n = rng.randint(5, 250)
    b = format(n, "b")
    return {"skill": "data representation (binary, integers, real numbers, characters)",
            "text": f"Convert {n} to binary.", "answer": b,
            "mistakes": {b[::-1]: "The bits are reversed: the first remainder is the rightmost bit.",
                         format(n, "o"): "That is octal; binary uses only 0 and 1.",
                         format(n + 1, "b"): "Off by one: check the last division."},
            "hint": "Divide by 2 again and again and read the remainders from bottom to top."}


def storage_question(rng: random.Random) -> Dict:
    w, h, bits = rng.choice([(100, 50), (640, 480), (200, 100)]) + (rng.choice([8, 16, 24]),)
    kb = w * h * bits / 8 / 1024
    return {"skill": "vector and bitmap graphics", "text": f"A {w} x {h} bitmap uses {bits} bits per pixel. How "
            "many kilobytes does it take? (1 KB = 1024 bytes, 2 decimal places)", "answer": f"{kb:.2f}",
            "mistakes": {f"{w * h * bits / 1024:.2f}": "You forgot to divide by 8 to turn bits into bytes.",
                         f"{w * h * bits / 8 / 1000:.2f}": "Use 1024 bytes per kilobyte, not 1000."},
            "hint": "pixels x bits per pixel gives bits; divide by 8 for bytes, then by 1024 for KB."}


def quadratic_question(rng: random.Random) -> Dict:
    r1, r2 = rng.randint(-6, 6), rng.randint(-6, 6)
    b, c = -(r1 + r2), r1 * r2
    ans = ",".join(str(x) for x in sorted({r1, r2}))
    return {"skill": "quadratic equations", "text": f"Solve x^2 {'+' if b >= 0 else '-'} {abs(b)}x "
            f"{'+' if c >= 0 else '-'} {abs(c)} = 0 (roots separated by a comma, smallest first).", "answer": ans,
            "mistakes": {",".join(str(-x) for x in sorted({-r1, -r2})[::-1]) if r1 != r2 else "": "",
                         ",".join(str(x) for x in sorted({-r1, -r2})): "The signs are flipped: if (x - a) = 0 then "
                                                                        "x = a."},
            "hint": "Find two numbers that multiply to the constant term and add to the x coefficient, then factor."}


def kinematics_question(rng: random.Random) -> Dict:
    u, a, t = rng.randint(0, 10), rng.randint(1, 5), rng.randint(2, 8)
    v = u + a * t
    return {"skill": "kinematics", "text": f"A car starts at {u} m/s and speeds up at {a} m/s^2 for {t} s. What is "
            "its final speed in m/s?", "answer": str(v),
            "mistakes": {str(a * t): "You left out the starting speed u.", str(u * t + a): "Use v = u + at."},
            "hint": "v = u + a t"}


GENERATORS = {"binary": binary_question, "storage": storage_question, "quadratic": quadratic_question,
              "kinematics": kinematics_question}


def make_questions(kind: str, n: int = 10, seed: int = 0) -> List[Dict]:
    rng = random.Random(seed)
    return [dict(GENERATORS[kind](rng), id=f"{kind}-{seed}-{i}") for i in range(n)]


def check_answer(q: Dict, given: str) -> Dict:
    g = str(given).strip().replace(" ", "")
    if g == str(q["answer"]).replace(" ", ""):
        return {"correct": True, "feedback": "Correct."}
    why = q.get("mistakes", {}).get(g)
    return {"correct": False, "feedback": why or "Not quite.", "hint": q.get("hint", "")}


# ---- Python exercises checked automatically ----
EXERCISES = {
    "running_total": {"skill": "standard algorithms (input validation, running total, traversing an array)",
                      "task": "Write total(nums) that returns the sum of a list without using sum().",
                      "func": "total", "tests": [[[[1, 2, 3]], 6], [[[]], 0], [[[-4, 4, 10]], 10]], "banned": ["sum("]},
    "count_over": {"skill": "standard algorithms (input validation, running total, traversing an array)",
                   "task": "Write count_over(marks, limit) that counts marks above limit.", "func": "count_over",
                   "tests": [[[[50, 70, 90], 60], 2], [[[], 10], 0]], "banned": []},
    "grade": {"skill": "selection (if)", "task": "Write grade(mark): 'A' for 70+, 'B' for 60-69, 'C' for 50-59, "
              "else 'Fail'.", "func": "grade", "tests": [[[70], "A"], [[69], "B"], [[50], "C"], [[12], "Fail"]],
              "banned": []},
}


def check_python(code: str, exercise: str, timeout: int = 5) -> Dict:
    """Runs the student's code in a separate Python process with a time limit and compares the results."""
    ex = EXERCISES[exercise]
    for b in ex["banned"]:
        if b in code:
            return {"passed": 0, "total": len(ex["tests"]), "feedback": f"Please do it without {b.rstrip('(')}."}
    harness = code + "\n\nimport json, sys\nres = []\nfor args, want in json.loads(sys.argv[1]):\n" \
        f"    try:\n        got = {ex['func']}(*args)\n        res.append([got == want, repr(got)])\n" \
        "    except Exception as e:\n        res.append([False, type(e).__name__ + ': ' + str(e)])\nprint(json.dumps(res))\n"
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "answer.py"
        f.write_text(harness, encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, "-I", str(f), json.dumps(ex["tests"])], capture_output=True,
                               text=True, timeout=timeout, cwd=d)
        except subprocess.TimeoutExpired:
            return {"passed": 0, "total": len(ex["tests"]), "feedback": "Took too long: is there a loop that never "
                    "ends?"}
    if r.returncode != 0:
        last = (r.stderr.strip().splitlines() or ["error"])[-1]
        return {"passed": 0, "total": len(ex["tests"]), "feedback": f"The code did not run: {last}"}
    res = json.loads(r.stdout.strip().splitlines()[-1])
    passed = sum(1 for ok, _ in res if ok)
    fails = [f"{ex['func']}{tuple(t[0])} gave {got}, expected {t[1]!r}" for (ok, got), t in zip(res, ex["tests"])
             if not ok]
    return {"passed": passed, "total": len(res), "feedback": "All tests pass." if not fails else fails[0]}


# ---- mock tests, weak topics, plans ----
def mock_test(bank: List[Dict], weights: Dict[str, float], n: int = 20, seed: int = 0) -> List[Dict]:
    """Questions in proportion to each area's weight, like a past paper."""
    rng = random.Random(seed)
    total = sum(weights.values()) or 1
    out = []
    for skill, w in weights.items():
        pool = [q for q in bank if q["skill"] == skill]
        k = min(len(pool), max(1, round(n * w / total)))
        out += rng.sample(pool, k)
    return out[:n]


def weak_topics(model: Model, student: str, skills: List[str]) -> List[Dict]:
    rows = [{"skill": s, "p": round(model.p(student, s), 2), "zone": zone(model.p(student, s))} for s in skills]
    return sorted([r for r in rows if r["zone"] != "mastered"], key=lambda r: r["p"])


def week_plan(model: Model, student: str, skills: List[str], sessions: int = 3, per_session: int = 2,
              start: Optional[date] = None) -> List[Dict]:
    start = start or date.today()
    weak = weak_topics(model, student, skills)
    days = [start + timedelta(days=round(i * 7 / sessions)) for i in range(sessions)]
    plan = []
    for i, d in enumerate(days):
        chunk = weak[i * per_session:(i + 1) * per_session] or weak[:per_session]
        plan.append({"date": d.isoformat(), "skills": [c["skill"] for c in chunk],
                     "mode": ["teach first" if c["zone"] == "teach" else "practise" for c in chunk]})
    return plan


def few_answers(ans: List[Tuple[str, str, int]], min_answers: int = 20) -> Dict[str, int]:
    """Students whose estimates rest on too few answers to trust."""
    n = defaultdict(int)
    for st, _, _ in ans:
        n[st] += 1
    return {s: c for s, c in n.items() if c < min_answers}


def parent_report(model: Model, student: str, skills: List[str], this_week: int, last_week: int,
                  lang: str = "en") -> str:
    weak = weak_topics(model, student, skills)
    done = [s for s in skills if zone(model.p(student, s)) == "mastered"]
    if lang == "ur":
        return (f"{student} ki is hafte ki report: {this_week} sawal hal kiye (pichhle hafte {last_week}). Achha kar "
                f"rahe hain: {', '.join(done[:4]) or 'abhi koi nahi'}. Mehnat chahiye: "
                f"{', '.join(w['skill'] for w in weak[:3]) or 'koi nahi'}. Ghar par roz 15 minute dohrana madad "
                "karega.")
    return (f"Weekly report for {student}: {this_week} questions answered (last week {last_week}). Doing well in: "
            f"{', '.join(done[:4]) or 'none yet'}. Needs work: {', '.join(w['skill'] for w in weak[:3]) or 'none'}. "
            "Fifteen minutes of review at home each day will help.")


def class_view(model: Model, students: List[str], skills: List[str]) -> List[Dict]:
    out = []
    for st in students:
        ps = {s: model.p(st, s) for s in skills}
        teach = [s for s, p in ps.items() if zone(p) == "teach"]
        out.append({"student": st, "mastered": sum(zone(p) == "mastered" for p in ps.values()),
                    "teach_first": len(teach), "mean_p": round(sum(ps.values()) / len(ps), 2), "weakest": teach[:3]})
    return sorted(out, key=lambda r: r["mean_p"])


def needs_help(view: List[Dict], max_mean: float = 0.6, min_teach: int = 3) -> List[str]:
    return [r["student"] for r in view if r["mean_p"] < max_mean or r["teach_first"] >= min_teach]


def class_dashboard(view: List[Dict], skills: List[str], title: str = "Class") -> str:
    rows = "".join(
        f"<tr><td>{r['student']}</td><td><svg width='220' height='14'><rect width='{220 * r['mean_p']:.0f}' "
        f"height='14' fill='{GREEN if r['mean_p'] >= 0.85 else YELLOW if r['mean_p'] >= 0.6 else RED}'/></svg> "
        f"{r['mean_p']:.2f}</td><td>{r['mastered']}/{len(skills)}</td><td>{', '.join(r['weakest'])}</td></tr>"
        for r in view)
    return (f"<!doctype html><meta charset='utf-8'><title>{title}</title><body style='font-family:sans-serif;"
            f"max-width:900px;margin:2em auto'><h1 style='color:{BLUE}'>{title}</h1><table border='1' cellpadding='4'"
            f" style='border-collapse:collapse'><tr><th>Student</th><th>Average chance right</th><th>Mastered</th>"
            f"<th>Teach first</th></tr>{rows}</table><p>Green mastered, yellow practising, red teach first.</p></body>")


def homework(kind: str, students: List[str], n: int = 5, due: Optional[date] = None) -> Dict[str, Dict]:
    """Each student gets different numbers (seeded by name), so answers cannot simply be copied."""
    due = due or date.today() + timedelta(days=7)
    out = {}
    for st in students:
        seed = int(hashlib.sha256(st.encode()).hexdigest()[:8], 16)
        out[st] = {"due": due.isoformat(), "questions": make_questions(kind, n, seed)}
    return out


def mark_homework(hw: Dict, answers: List[str]) -> Dict:
    res = [check_answer(q, a) for q, a in zip(hw["questions"], answers)]
    return {"score": sum(r["correct"] for r in res), "out_of": len(hw["questions"]), "feedback": res}


def pseudonym(name: str, salt: str = "") -> str:
    return "student-" + hashlib.sha256((salt + name.lower()).encode()).hexdigest()[:6]


def hide_names(rows: List[Dict], key: str = "student", salt: str = "") -> List[Dict]:
    return [dict(r, **{key: pseudonym(r[key], salt)}) for r in rows]


def explain(q: Dict, lang: str = "en", translate: Optional[Callable[[str, str], str]] = None) -> str:
    """The hint in English or Urdu; `translate(text, lang)` (for example LinguaFlow) is used when given."""
    text = q.get("hint", "")
    if lang == "en" or not text:
        return text
    return translate(text, lang) if translate else text
