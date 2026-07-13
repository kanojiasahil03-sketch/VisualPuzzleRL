# VisualPuzzleRL — Project Memory

## Decision 001 — Final puzzle type
The project targets irregular, non-interlocking, scissor-cut-like pieces, not square-grid or tab-and-hole commercial puzzles.

## Decision 002 — PPO role
MaskablePPO remains the main sequential decision-maker.

## Decision 003 — Ground-truth restriction
true_edges are allowed only for supervised labels, reward, and evaluation.

## Decision 004 — Reference-image restriction
The solved source image is not used during final inference.

## Decision 005 — Action masking
Invalid and repeated actions must remain masked.

## Decision 006 — Candidate count
For 12 pieces there are 66 unordered candidate pairs.

## Decision 007 — Feature MLP
The feature MLP achieved aggregate test AUC 0.9528 and separation +0.6531. It is a strong baseline but does not add new raw-pixel information.

## Decision 008 — Learned ranking
Greedy ranking by feature-MLP probability was worse than handcrafted final_score. Do not replace handcrafted ranking automatically.

## Decision 009 — PPO is not greedy
PPO and greedy selected different actions. Similar aggregate metrics came from a small repeated test set, not identical policies.

## Decision 010 — Whole-piece visual architecture
- frozen ResNet18
- 512-d piece embeddings
- mean global context
- pair features `[z_a, z_b, |z_a-z_b|, z_a*z_b, z_global]`
- MLP compatibility head

## Decision 011 — Whole-piece visual result
- AUC: 0.7047
- Precision@T: 0.560
- Recall@T: 0.560
- Separation: +0.1259
- Mean per-puzzle AUC: 0.7120 ± 0.0451

Conclusion: it learns broad visual context but not precise adjacency.

## Decision 012 — The visual baseline is not wasted
It is a valid learned-context baseline and motivates a boundary-focused model.

## Decision 013 — Bbox is privileged
Current bbox values encode original source-image positions. Current final_score includes 0.25 × bbox_score.

## Decision 014 — Correct bbox role
BBox may be used for generation, cropping, ground truth, debugging, and privileged baselines, but not final non-privileged inference.

## Decision 015 — Baseline separation
- privileged handcrafted with bbox
- non-privileged handcrafted without bbox
- whole-piece visual baseline
- proposed boundary-aware visual + PPO

## Decision 016 — Avoid direction leakage
A closest-bbox-side boundary model could leak original placement. Boundary extraction must use visible evidence only.

## Decision 017 — Combined MLP
A no-bbox handcrafted + visual-probability MLP is a useful diagnostic, not automatically the main contribution.

## Decision 018 — More data is helpful but not sufficient
More images improve generalisation but do not automatically solve the whole-piece architecture limitation.

## Decision 019 — Split by source image
Different cuts from one source image must not cross train and final test.

## Decision 020 — Test set size
Ten test puzzles are too small for stable small performance differences. A larger final test set is preferred.

## Decision 021 — Scope control
Defer GNNs, attention, ViTs, and large end-to-end changes until the core boundary-aware experiment is complete.

## Decision 022 — Git safety
Do not use `git add -A` at repository root. Stage only intended Stage 6 files.

## Current next action
1. Add documentation.
2. Audit source-image separation.
3. Run no-bbox ablation.
4. Measure complementarity.
5. Design non-privileged boundary-aware context.
