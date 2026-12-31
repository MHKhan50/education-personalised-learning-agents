"""python -m learnpath.classroom_cli class --answers answers.csv --skills-from questions.csv [--out out]
   python -m learnpath.classroom_cli homework --kind binary --students ali,sara,omar [--out out]
   python -m learnpath.classroom_cli check --exercise grade --code answer.py
   python -m learnpath.classroom_cli topics --syllabus sqa_n5_computing"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from . import classroom as C
from .tutor import Model, read_answers


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="learnpath.classroom_cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("class", help="class dashboard, who needs help, weekly plans")
    c.add_argument("--answers", required=True)
    c.add_argument("--skills-from", required=True, help="questions.csv (question_id,skill)")
    c.add_argument("--hide-names", action="store_true")
    c.add_argument("--lang", default="en", choices=["en", "ur"])
    c.add_argument("--out", type=Path, default=Path("out"))
    h = sub.add_parser("homework", help="different numbers for each student")
    h.add_argument("--kind", choices=sorted(C.GENERATORS), required=True)
    h.add_argument("--students", required=True)
    h.add_argument("--n", type=int, default=5)
    h.add_argument("--out", type=Path, default=Path("out"))
    k = sub.add_parser("check", help="check a Python exercise")
    k.add_argument("--exercise", choices=sorted(C.EXERCISES), required=True)
    k.add_argument("--code", type=Path, required=True)
    t = sub.add_parser("topics")
    t.add_argument("--syllabus", choices=sorted(C.TOPICS), required=True)
    a = ap.parse_args(argv)
    if a.cmd == "topics":
        for area, items in C.TOPICS[a.syllabus].items():
            print(f"{area}: " + "; ".join(items))
    elif a.cmd == "check":
        print(json.dumps(C.check_python(a.code.read_text(encoding="utf-8"), a.exercise), indent=1))
    elif a.cmd == "homework":
        a.out.mkdir(parents=True, exist_ok=True)
        hw = C.homework(a.kind, [s.strip() for s in a.students.split(",") if s.strip()], a.n)
        (a.out / "homework.json").write_text(json.dumps(hw, indent=1), encoding="utf-8")
        print(f"homework for {len(hw)} students written to {a.out}/homework.json")
    else:
        ans = read_answers(a.answers)
        skills = sorted({r["skill"] for r in csv.DictReader(open(a.skills_from, encoding="utf-8"))})
        m = Model(ans)
        students = sorted({s for s, _, _ in ans})
        view = C.class_view(m, students, skills)
        a.out.mkdir(parents=True, exist_ok=True)
        shown = C.hide_names(view) if a.hide_names else view
        (a.out / "class.html").write_text(C.class_dashboard(shown, skills), encoding="utf-8")
        plans = {s: C.week_plan(m, s, skills) for s in students}
        (a.out / "plans.json").write_text(json.dumps(plans, indent=1), encoding="utf-8")
        reports = {s: C.parent_report(m, s, skills, sum(1 for x in ans if x[0] == s), 0, a.lang) for s in students}
        (a.out / "parent_reports.json").write_text(json.dumps(reports, indent=1, ensure_ascii=False), encoding="utf-8")
        print("Needs help:", ", ".join(C.needs_help(view)) or "nobody")
        few = C.few_answers(ans)
        if few:
            print("Too few answers to trust yet:", ", ".join(f"{s} ({n})" for s, n in few.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
