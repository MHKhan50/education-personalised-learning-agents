# Personalised Learning: How Much Does Knowing the Student Help?

**A tutoring system decides the next exercise from its guess of whether the student will get it right. How much of
that guess comes from the exercise, how much from practice on the skill, and how much from the student?**

Version `0.1.0` · Python 3.9+ · numpy, scipy, scikit-learn · CPU, about 2 minutes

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

## Results
AUC on the test students (higher is better). Interval: bootstrap over test students.

| Model | ASSISTments 2009 | STATICS 2011 |
|---|---|---|
| global | 0.500 | 0.500 |
| skill | 0.620 | 0.796 |
| student | 0.682 | 0.610 |
| PFA | 0.715 | 0.796 |
| **PFA + student** | **0.734** | **0.818** |
| PFA + student minus PFA | +0.016 to +0.021 | +0.015 to +0.028 |
| PFA minus skill | +0.083 to +0.109 | −0.000 to +0.000 |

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
3. **These simple models set the bar.** Published deep knowledge-tracing models report about 0.82 on ASSISTments
   2009 and 0.84 on STATICS on the same split (DKVMN paper). The gap shows how much a learned memory of the student
   adds beyond counts, which is the question for a personalised-learning agent.

**Limits.** Two datasets and one split each; ASSISTments 2009 has known duplicate rows in the original release (this
uses the cleaned "updated" version); AUC measures ranking, not whether the next exercise was a good choice for the
student; no deep model is trained here.

## Run
```bash
bash scripts/run.sh
```
Output: `results/summary.json`.

## Related work
- Pavlik, Cen and Koedinger (2009). Performance factors analysis: a new alternative to knowledge tracing. AIED.
- Piech et al. (2015). Deep knowledge tracing. NeurIPS.
- Zhang, Shi, King and Yeung (2017). Dynamic key-value memory networks for knowledge tracing. WWW.

## Licence and citation
Code: MIT. See `CITATION.cff`. The datasets keep their own terms of use; please cite them as above.
