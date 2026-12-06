#!/bin/bash
# Downloads the DKVMN preprocessed data from the authors' GitHub repository (not committed), runs tests and the evaluation (about 2 minutes).
set -e
cd "$(dirname "$0")/.."
python3 -m pip install --user -q numpy scipy scikit-learn pytest
PYTHONPATH=src python3 -m pytest -q
PYTHONPATH=src python3 -m learnpath.run
