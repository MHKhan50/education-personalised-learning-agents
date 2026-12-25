# Personalised Learning: How Much Does Knowing the Student Help?

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25128648.svg)](https://doi.org/10.5281/zenodo.25128648)
[![tests](https://github.com/MHKhan50/education-personalised-learning-agents/actions/workflows/tests.yml/badge.svg)](https://github.com/MHKhan50/education-personalised-learning-agents/actions/workflows/tests.yml)

**A tutoring system decides the next exercise from its guess of whether the student will get it right. How much of
that guess comes from the exercise, how much from practice on the skill, and how much from the student?**

Version `0.2.0` · Python 3.9+ · numpy, scipy, scikit-learn, PyTorch (DKT) · CPU: counts about 2 minutes, DKT about 40 minutes

## Data
Two real tutor logs, in the preprocessed train/test split published with DKVMN (Zhang et al., 2017, WWW; MIT),
downloaded from the authors' GitHub repository and not committed:
- **ASSISTments 2009-2010** skill builder (Feng, Heffernan and Koedinger, 2009): school maths, 110 skills;
  2,921 train students, 1,230 test students, 101,419 test answers, 65.9% correct.
- **STATICS 2011** (PSLC DataShop): an engineering statics course, 1,223 items; 229 train and 104 test students,
  59,113 test answers, 77.3% correct.

Test students are never seen in training, so every model has to learn the student from that student's own earlier
answers only.

## Models
| Model | What it knows |
|---|---|
| global | the overall correct rate |
| skill | how hard the skill (or item) is |
| student | the student's own running correct rate |
| PFA | skill difficulty plus earlier successes and failures on this skill (Pavlik, Cen and Koedinger, 2009) |
| PFA + student | PFA plus the student's earlier successes and failures on all skills (general ability) |
| DKT | an LSTM that reads the student's whole answer history (Piech et al., 2015); 100 hidden units, windows of 200 answers |

## Results
AUC on the test students (higher is better). Interval: bootstrap over test students.

| Model | ASSISTments 2009 | STATICS 2011 |
|---|---|---|
| global | 0.500 | 0.500 |
| skill | 0.620 | 0.796 |
| student | 0.682 | 0.610 |
| PFA | 0.715 | 0.796 |
| **PFA + student** | **0.734** | **0.818** |
| DKT, single seed (3 seeds) | 0.820 (0.820–0.820) | 0.830 (0.829–0.830) |
| **DKT, 3 seeds averaged** | **0.826** | **0.835** |
| DKT (3 seeds) minus PFA + student | +0.092 | +0.017 |
| PFA + student minus PFA | +0.016 to +0.021 | +0.015 to +0.028 |
| PFA minus skill | +0.083 to +0.109 | −0.000 to +0.000 |

![AUC by knowledge-tracing model](figures/knowledge_tracing_auc.png)

AUC by the answer's position in the student's sequence, PFA + student vs PFA:

| Answers so far | ASSISTments: n, PFA → +student | STATICS: n, PFA → +student |
|---|---|---|
| 1-5 | 5,782: 0.695 → 0.717 | 520: 0.813 → 0.842 |
| 6-20 | 12,717: 0.742 → 0.754 | 1,552: 0.825 → 0.851 |
| 21-50 | 14,679: 0.727 → 0.749 | 3,019: 0.751 → 0.805 |
| 51+ | 68,241: 0.706 → 0.725 | 54,022: 0.794 → 0.815 |

**What the numbers say**
1. **What matters depends on the course.** In ASSISTments the skill alone is a weak signal (0.620) and practice on
   the skill adds the most (+0.09). In STATICS each item is rarely repeated, so practice counts add nothing and item
   difficulty carries almost everything (0.796).
2. **Knowing the student always helps, by about two AUC points**, in both courses and at every stage of the
   sequence, including the first five answers. The general-ability signal builds up quickly.
3. **A learned memory of the student adds a lot in one course and little in the other.** DKT beats the best count
   model by 9 AUC points on ASSISTments (0.826 against 0.734) but by under 2 on STATICS (0.835 against 0.818). In
   ASSISTments the order and mix of skills a student meets carries information that success and failure counts lose;
   in STATICS, where item difficulty already explains most of the signal, there is little left to learn.
4. **The DKT result matches the literature.** The DKVMN paper reports DKT at 0.805 (ASSISTments 2009) and 0.802
   (STATICS), and DKVMN at 0.816 and 0.828, on the same data. This run's single seeds (0.820 and 0.830) are in that
   range; the three seeds differ by less than 0.001, so the gap to the count models is not noise.

**Limits.** Two datasets and one split each; ASSISTments 2009 has known duplicate rows in the original release (this
uses the cleaned "updated" version); AUC measures ranking, not whether the next exercise was a good choice for the
student; DKT was not tuned (one setting, 20 epochs), so its numbers are a floor for deep models, not a ceiling.

## Run
```bash
bash scripts/run.sh          # count models
bash scripts/run_dkt_mac.sh  # deep knowledge tracing, 3 seeds (needs PyTorch)
```
Output: `results/summary.json`, `results/dkt_summary.json`.

## Related work
- Pavlik, Cen and Koedinger (2009). Performance factors analysis: a new alternative to knowledge tracing. AIED.
- Piech et al. (2015). Deep knowledge tracing. NeurIPS.
- Zhang, Shi, King and Yeung (2017). Dynamic key-value memory networks for knowledge tracing. WWW.

## Licence and citation
Code: MIT. See `CITATION.cff`. The datasets keep their own terms of use; please cite them as above.

## Authors

**Muzammal Hussain**

Software engineer, data scientist and AI researcher based in Glasgow, United Kingdom (ORCID: [0009-0001-2570-5686](https://orcid.org/0009-0001-2570-5686)).
