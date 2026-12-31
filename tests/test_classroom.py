import json
from datetime import date
from pathlib import Path

from learnpath import classroom as C
from learnpath.classroom_cli import main
from learnpath.tutor import Model, read_answers

X = Path(__file__).resolve().parents[1] / "examples"


def test_topics_and_schedule():
    assert "selection (if)" in C.topics("sqa_n5_computing") and "kinematics" in C.topics("pk_matric_physics")
    log = [("ali", "loops", 1, "2026-12-01"), ("ali", "loops", 1, "2026-12-02"), ("ali", "arrays", 0, "2026-12-05")]
    due = C.review_schedule(log, date(2026, 12, 10))
    assert {d["skill"] for d in due} == {"loops", "arrays"}
    assert next(d for d in due if d["skill"] == "loops")["gap_days"] == 3


def test_generated_questions_and_hints():
    q = C.make_questions("binary", 3, seed=1)[0]
    assert C.check_answer(q, q["answer"])["correct"]
    r = C.check_answer(q, q["answer"][::-1]) if q["answer"] != q["answer"][::-1] else {"feedback": "reversed"}
    assert "reversed" in r["feedback"]
    s = C.make_questions("storage", 1, seed=2)[0]
    wrong = next(k for k, v in s["mistakes"].items() if "divide by 8" in v)
    assert "divide by 8" in C.check_answer(s, wrong)["feedback"]
    k = C.make_questions("kinematics", 1)[0]
    assert C.check_answer(k, k["answer"])["correct"]


def test_python_checker():
    good = "def grade(m):\n    return 'A' if m >= 70 else 'B' if m >= 60 else 'C' if m >= 50 else 'Fail'\n"
    assert C.check_python(good, "grade")["passed"] == 4
    bad = "def grade(m):\n    return 'A' if m > 70 else 'Fail'\n"
    r = C.check_python(bad, "grade")
    assert r["passed"] == 1 and "expected 'A'" in r["feedback"]
    assert "without sum" in C.check_python("def total(n):\n    return sum(n)\n", "running_total")["feedback"]
    assert "too long" in C.check_python("def total(n):\n    while True: pass\n", "running_total", timeout=2)["feedback"]


def test_class_tools(tmp_path):
    ans = read_answers(X / "answers.csv")
    m = Model(ans)
    skills = sorted({s for _, s, _ in ans})
    students = sorted({s for s, _, _ in ans})
    view = C.class_view(m, students, skills)
    assert len(view) == len(students) and view[0]["mean_p"] <= view[-1]["mean_p"]
    plan = C.week_plan(m, students[0], skills, start=date(2027, 1, 4))
    assert len(plan) == 3 and plan[0]["date"] == "2027-01-04"
    assert "Weekly report" in C.parent_report(m, students[0], skills, 30, 20)
    assert "hafte" in C.parent_report(m, students[0], skills, 30, 20, "ur")
    hw = C.homework("binary", ["ali", "sara"], 3)
    assert hw["ali"]["questions"][0]["text"] != hw["sara"]["questions"][0]["text"]
    assert C.mark_homework(hw["ali"], [q["answer"] for q in hw["ali"]["questions"]])["score"] == 3
    hidden = C.hide_names(view)
    assert all(r["student"].startswith("student-") for r in hidden)
    assert C.RED in C.class_dashboard(view, skills) or C.YELLOW in C.class_dashboard(view, skills)
    bank = [{"question_id": f"Q{i}", "skill": s} for i, s in enumerate(skills * 3)]
    assert len({q["skill"] for q in C.first_quiz(bank)}) == min(10, len(skills))
    mt = C.mock_test(bank, {skills[0]: 2, skills[1]: 1}, n=3)
    assert sum(q["skill"] == skills[0] for q in mt) == 2
    out = tmp_path / "o"
    assert main(["class", "--answers", str(X / "answers.csv"), "--skills-from", str(X / "questions.csv"),
                 "--hide-names", "--out", str(out)]) == 0
    assert (out / "class.html").exists() and json.loads((out / "plans.json").read_text())
