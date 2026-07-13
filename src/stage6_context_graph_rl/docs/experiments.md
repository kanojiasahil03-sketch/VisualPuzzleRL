# VisualPuzzleRL — Experiment Log

## Experiment 001 — Early PPO baseline
The agent completed puzzles but accepted approximately 37 wrong edges on average.

Conclusion: candidate compatibility was too weak.

---

## Experiment 002 — Bbox adjacency
Adding bbox adjacency reduced wrong edges from approximately 37 to approximately 10–11.

Later interpretation: bbox uses original source-image position and is privileged.

---

## Experiment 003 — Wrong-budget PPO
Historical best under one specific reward configuration:
- PPO solve rate: approximately 0.96
- Greedy solve rate: approximately 0.80
- PPO reward: approximately 43.605
- Greedy reward: approximately 40.903
- PPO wrong: approximately 6.3
- Greedy wrong: approximately 6.2

---

## Experiment 004 — Longer PPO training
Longer training did not consistently improve the policy. Later results returned to approximately 0.80 solve rate.

---

## Experiment 005 — Feature-based edge classifier
Training data:
- 50 puzzles
- 3300 candidate pairs
- 1218 positives
- 2082 negatives

Results:
- Hand-designed AUC: 0.9506
- Feature MLP AUC: 0.9528
- Hand separation: +0.2131
- Feature MLP separation: +0.6531

Conclusion: improved calibration/separation, little new ranking signal.

---

## Experiment 006 — Learned probability as greedy ranking
Hand-designed:
- solve rate: 0.80
- average wrong: 5.8
- F1: 0.892

Learned probability:
- solve rate: 0.60
- average wrong: 6.8
- F1: 0.868

Hybrid rankings also failed to beat handcrafted ranking.

---

## Experiment 007 — Feature probability added to PPO
Observation size: 863.

Greedy:
- solve rate: 0.80
- average reward: approximately 39.498
- average steps: 30.90
- average correct: 24.70
- average wrong: 6.20

PPO:
- solve rate: 0.80
- average reward: approximately 39.533
- average steps: 30.90
- average correct: 24.70
- average wrong: 6.20

---

## Experiment 008 — PPO versus greedy action analysis
PPO selected different actions on several states and produced different per-puzzle wrong counts.

Conclusion: PPO is not secretly using greedy.

---

## Experiment 009 — Whole-piece visual smoke test
Three epochs:
- AUC: 0.6808
- Precision@T: 0.532
- Separation: +0.0033

Conclusion: pipeline worked but model was undertrained.

---

## Experiment 010 — Whole-piece visual full training

| Method | AUC | P@T | R@T | Separation |
|---|---:|---:|---:|---:|
| Hand-designed | 0.9506 | 0.872 | 0.872 | +0.2131 |
| Visual context | 0.7047 | 0.560 | 0.560 | +0.1259 |
| Feature MLP | 0.9528 | 0.860 | 0.860 | +0.6531 |

Per-puzzle AUC:
- Hand-designed: 0.9582 ± 0.0330
- Visual context: 0.7120 ± 0.0451
- Feature MLP: 0.9526 ± 0.0306

Conclusion: whole-piece context is meaningful but insufficient for precise edge matching.

---

## Experiment 011 — Bbox leakage audit
Finding: candidate_generator.py computes original-layout bbox proximity and final_score includes 0.25 × bbox_score.

Conclusion: current handcrafted final_score is a privileged spatial baseline.

---

## Planned Experiment 012 — Source-image split audit
Record train, validation, and test source counts and any overlap.

---

## Planned Experiment 013 — No-bbox ablation
Compare:
1. handcrafted with bbox
2. handcrafted without bbox
3. visual context
4. no-bbox handcrafted + visual context

---

## Planned Experiment 014 — Complementarity table
At top-T ranking per puzzle:
- both correct
- handcrafted only correct
- visual only correct
- both wrong

---

## Planned Experiment 015 — Combined classifier
Use non-privileged handcrafted features plus visual-context probability.

---

## Planned Experiment 016 — Boundary-aware context
Use visible boundary evidence, global context, and no original-layout coordinates.

---

## Planned Experiment 017 — PPO with best non-privileged context
Keep reward, dataset, masks, and PPO hyperparameters fixed.

---

## Experiment template

```text
Experiment ID:
Date:
Git commit:
Branch:
Dataset:
Source-image split:
Model:
Model path:
Training configuration:
Reward configuration:
Random seed:
Evaluation script:
Metrics:
Per-puzzle results:
Interpretation:
Decision:
```
