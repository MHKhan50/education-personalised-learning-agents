import numpy as np
import pytest

from learnpath.dkt import WINDOW, windows


def test_windows_shift_and_mask():
    X, Q, Y, M = windows([{"q": [1, 2, 1], "a": [1, 0, 1]}], n_q=3)
    assert X.shape == (1, WINDOW) and M[0].sum() == 2
    assert X[0, :2].tolist() == [1 + 3 * 1, 2 + 3 * 0] and Q[0, :2].tolist() == [2, 1] and Y[0, :2].tolist() == [0, 1]


def test_long_sequences_are_cut():
    s = {"q": [1] * (2 * WINDOW + 5), "a": [1] * (2 * WINDOW + 5)}
    X, Q, Y, M = windows([s], n_q=2)
    assert len(X) == 3 and M.sum() == 2 * WINDOW + 4


def test_dkt_learns_a_simple_pattern():
    torch = pytest.importorskip("torch")
    from sklearn.metrics import roc_auc_score

    from learnpath.dkt import train_predict
    rng = np.random.default_rng(0)
    def pop(n):
        return [{"q": rng.integers(1, 4, 30).tolist(), "a": [int(rng.random() < .9)] * 30 if rng.random() < .5
                 else [int(rng.random() < .1)] * 30} for _ in range(n)]
    p, y = train_predict(pop(200), pop(50), n_q=4, epochs=5)
    assert roc_auc_score(y, p) > 0.8
