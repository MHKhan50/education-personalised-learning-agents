#!/bin/bash
# Deep knowledge tracing (LSTM, 3 seeds x 2 datasets) on CPU; about 30-60 minutes on an M4. Pushes the summary.
set -e
cd "$(dirname "$0")/.."
python3 -m pip install --user -q numpy scipy scikit-learn torch pytest
PYTHONPATH=src python3 -m pytest -q
[ -f results/summary.json ] || PYTHONPATH=src python3 -m learnpath.run
PYTHONPATH=src python3 -m learnpath.run_dkt
git add results/dkt_summary.json && git commit -qm "Results: deep knowledge tracing, 3 seeds" && (git push -q || (git pull --rebase -q && git push -q)) && echo done
