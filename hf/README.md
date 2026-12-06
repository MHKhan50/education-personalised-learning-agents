---
license: mit
library_name: pytorch
tags: [knowledge-tracing, education, lstm, dkt, assistments, statics]
pipeline_tag: tabular-classification
---
# Deep Knowledge Tracing (DKT) for ASSISTments 2009 and STATICS 2011

Two small LSTM models that read a student's history of (skill, correct/incorrect) answers and predict whether the
next answer will be correct (Piech et al., 2015). Trained on the standard DKVMN train/test splits; test students were
never seen in training.

**Code, data preparation and the comparison with count-based models:**
https://github.com/MHKhan50/education-personalised-learning-agents

| Folder | Data | Test AUC (this seed) | Best count model (PFA + student) |
|---|---|---|---|
| `assist2009/` | ASSISTments 2009 (updated) | see `results.json` (3-seed mean 0.820) | 0.734 |
| `statics2011/` | STATICS 2011 | see `results.json` (3-seed mean 0.830) | 0.818 |

Each folder holds `model.safetensors` and `config.json`. Architecture: an embedding of `skill + n_skills × correct`
(size 100), one LSTM layer (100 units), dropout 0.2 and a linear layer with one output per skill; read the output for
the next skill. Inputs are cut into windows of 200 answers. Adam, learning rate 0.001, 20 epochs, batch 64.

## Use
```python
import json, torch
from safetensors.torch import load_file
cfg = json.load(open("assist2009/config.json")); w = load_file("assist2009/model.safetensors")
# rebuild with learnpath.dkt (same layer names: emb, lstm, out) and load_state_dict(w)
```

## Limits
Not tuned (one setting); predictions are for research on tutoring policies, not for grading students. The models
contain no student data, only learned weights; the training data keeps its own terms (ASSISTments, STATICS via
the DKVMN repository).

## Citation
Hussain, M. (2026). Personalised Learning: How Much Does Knowing the Student Help? GitHub,
MHKhan50/education-personalised-learning-agents.
