import numpy as np

from learnpath import data as D
from learnpath.models import predict_all, rows


def test_parse_three_line_format():
    s = D.parse("3\n1,2,1,\n1,0,1\n2\n5,5\n0,1\n")
    assert s == [{"q": [1, 2, 1], "a": [1, 0, 1]}, {"q": [5, 5], "a": [0, 1]}]


def test_rows_use_only_earlier_answers():
    R = rows([{"q": [1, 2, 1], "a": [1, 0, 1]}])
    # columns: student, position, q, succ on q, fail on q, succ all, fail all, answer
    assert R[2].tolist() == [0, 2, 1, 1, 0, 1, 1, 1]
    assert R[0].tolist()[3:7] == [0, 0, 0, 0]


def test_personalisation_helps_on_a_toy_population():
    rng = np.random.default_rng(0)
    def pop(n):
        out = []
        for _ in range(n):
            ab = rng.random() < .5
            q = rng.integers(0, 3, 30).tolist(); a = (rng.random(30) < (.9 if ab else .3)).astype(int).tolist()
            out.append({"q": q, "a": a})
        return out
    tr, te = rows(pop(200)), rows(pop(100))
    P = predict_all(tr, te)
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(te[:, 7], P["pfa_student"]) > roc_auc_score(te[:, 7], P["skill"]) + 0.2
