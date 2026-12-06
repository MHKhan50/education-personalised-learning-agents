"""ASSISTments 2009-2010 skill builder (Feng, Heffernan and Koedinger, 2009) and STATICS 2011 (Koedinger et al.,
PSLC DataShop), in the preprocessed train/test split published with DKVMN (Zhang et al., 2017, WWW; MIT).
Format: three lines per student (length, skill or question ids, 1/0 answers). Downloaded; not committed."""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Dict, List

REPO = "https://github.com/jennyzhang0215/DKVMN.git"
SETS = {"assist2009": ("assist2009_updated", "assist2009_updated"), "statics2011": ("STATICS", "STATICS")}


def fetch(root: str = "data") -> Path:
    p = Path(root) / "DKVMN"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", "--depth", "1", REPO, str(p)], check=True)
    return p / "data"


def parse(text: str) -> List[Dict]:
    lines = [l.strip().rstrip(",") for l in text.splitlines() if l.strip()]
    out = []
    for i in range(0, len(lines) - 2, 3):
        q = [int(x) for x in lines[i + 1].split(",") if x]
        a = [int(x) for x in lines[i + 2].split(",") if x]
        if len(q) == len(a) and q:
            out.append({"q": q, "a": a})
    return out


def load(name: str, root: str = "data") -> Dict[str, List[Dict]]:
    d, stem = SETS[name]; base = fetch(root) / d
    return {s: parse((base / f"{stem}_{s}.csv").read_text()) for s in ("train", "test")}
