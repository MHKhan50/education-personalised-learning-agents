from pathlib import Path

from learnpath.tutor import Model, main, note, plan, zone

EX = Path(__file__).resolve().parents[1] / "examples"


def bank(skills, n=3):
    return [{"question_id": f"{s}{i}", "skill": s, "text": ""} for s in skills for i in range(n)]


def test_zones():
    assert zone(0.9) == "mastered" and zone(0.7) == "practise" and zone(0.4) == "teach"


def test_more_success_raises_the_chance():
    ans = [("a", "x", 1)] * 3 + [("b", "x", 0)] * 3
    m = Model(ans)
    assert m.p("a", "x") > m.p("b", "x") and not m.fitted


def test_plan_practises_middle_skills_and_reviews_one_mastered():
    ans = [("s", "easy", 1)] * 8 + [("s", "mid", 1), ("s", "mid", 0), ("s", "mid", 1)] + [("s", "hard", 0)] * 6
    pl = plan(Model(ans), "s", bank(["easy", "mid", "hard"]), n=4)
    assert [s for s, _ in pl["zones"]["teach"]] == ["hard"]
    whys = [(q["skill"], q["why"]) for q in pl["next"]]
    assert ("easy", "review") in whys and all(sk != "hard" for sk, _ in whys)
    assert len({q["question_id"] for q in pl["next"]}) == len(pl["next"])


def test_fits_on_a_large_enough_log():
    ans = [(f"s{i % 20}", f"k{i % 5}", int((i * 7) % 10 < 6 + i % 5 // 2)) for i in range(400)]
    m = Model(ans)
    assert m.fitted and 0 < m.p("s1", "k1") < 1


def test_parent_note_in_roman_urdu():
    pl = {"student": "Ali", "zones": {"mastered": [("loops", 0.9)]}, "next": []}
    t = note(pl, "ur-roman")
    assert "Ali ki progress" in t and "loops" in t and "abhi kuch nahi" in t


def test_cli_on_examples(capsys):
    pl = main(["--answers", str(EX / "answers.csv"), "--bank", str(EX / "questions.csv"), "--student", "ali"])
    assert pl["next"] and "starting values" in pl["model"]
