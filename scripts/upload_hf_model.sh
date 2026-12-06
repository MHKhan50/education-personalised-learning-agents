#!/bin/bash
# Train one DKT seed per dataset with weights saved (about 15 minutes on CPU), then upload to Hugging Face.
# Needs a token from `hf auth login` (kept by the CLI, never in this repo).
set -e
cd "$(dirname "$0")/.."
python3 -m pip install --user -q torch safetensors huggingface_hub scikit-learn scipy
PYTHONPATH=src python3 -m learnpath.run_dkt --seeds 1 --save hf_model
cp hf/README.md hf_model/README.md && cp results/dkt_summary_saved.json hf_model/results.json
python3 - <<'P'
from huggingface_hub import HfApi
api = HfApi(); repo = "MHkhan50/dkt-knowledge-tracing-assist2009-statics2011"
api.create_repo(repo, exist_ok=True)
api.upload_folder(folder_path="hf_model", repo_id=repo)
print("https://huggingface.co/" + repo)
P
