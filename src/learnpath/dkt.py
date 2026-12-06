"""Deep knowledge tracing (Piech et al., 2015): an LSTM reads the student's (skill, correct) history and predicts the
next answer. Same train/test split as the count-based models; test students are never seen in training.
Sequences longer than 200 answers are cut into windows of 200, as in the DKVMN preprocessing."""
from __future__ import annotations

from typing import Dict, List

import numpy as np

WINDOW = 200


def windows(students: List[Dict], n_q: int):
    """(input ids, target skill ids, target correctness, mask) arrays for windows of WINDOW answers."""
    X, Q, Y, M = [], [], [], []
    for s in students:
        q, a = np.array(s["q"]), np.array(s["a"])
        for i in range(0, len(q), WINDOW):
            qq, aa = q[i:i + WINDOW + 1], a[i:i + WINDOW + 1]
            if len(qq) < 2:
                continue
            x = qq[:-1] + n_q * aa[:-1]           # interaction id: skill + n_q * correct
            pad = WINDOW - len(x)
            X.append(np.r_[x, np.zeros(pad, int)]); Q.append(np.r_[qq[1:], np.zeros(pad, int)])
            Y.append(np.r_[aa[1:], np.zeros(pad, int)]); M.append(np.r_[np.ones(len(x)), np.zeros(pad)])
    return np.array(X), np.array(Q), np.array(Y), np.array(M, bool)


def train_predict(train, test, n_q: int, seed: int = 0, epochs: int = 20, hidden: int = 100, lr: float = 1e-3,
                  save_to=None):
    import torch
    torch.manual_seed(seed); np.random.seed(seed)
    dev = "cpu"

    class DKT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(2 * n_q + 1, hidden)
            self.lstm = torch.nn.LSTM(hidden, hidden, batch_first=True)
            self.drop = torch.nn.Dropout(0.2)
            self.out = torch.nn.Linear(hidden, n_q + 1)

        def forward(self, x):
            h, _ = self.lstm(self.emb(x))
            return self.out(self.drop(h))

    Xtr, Qtr, Ytr, Mtr = (torch.tensor(a) for a in windows(train, n_q))
    Xte, Qte, Yte, Mte = (torch.tensor(a) for a in windows(test, n_q))
    m = DKT().to(dev); opt = torch.optim.Adam(m.parameters(), lr=lr)
    lossf = torch.nn.BCEWithLogitsLoss()
    n = len(Xtr)
    for ep in range(epochs):
        m.train(); perm = torch.randperm(n)
        for i in range(0, n, 64):
            b = perm[i:i + 64]
            logit = m(Xtr[b]).gather(2, Qtr[b].unsqueeze(-1)).squeeze(-1)
            loss = lossf(logit[Mtr[b]], Ytr[b][Mtr[b]].float())
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()
    m.eval()
    with torch.no_grad():
        p = torch.sigmoid(m(Xte).gather(2, Qte.unsqueeze(-1)).squeeze(-1))
    if save_to is not None:
        import json
        from pathlib import Path
        Path(save_to).mkdir(parents=True, exist_ok=True)
        from safetensors.torch import save_file
        save_file({k: v.contiguous() for k, v in m.state_dict().items()}, str(Path(save_to) / "model.safetensors"))
        Path(save_to, "config.json").write_text(json.dumps({"architecture": "DKT (embedding -> LSTM -> linear)",
            "n_skills": n_q, "hidden": hidden, "input_id": "skill + n_skills * correct", "window": WINDOW,
            "epochs": epochs, "seed": seed, "lr": lr, "dropout": 0.2}, indent=1))
    return p[Mte].numpy(), Yte[Mte].numpy()
