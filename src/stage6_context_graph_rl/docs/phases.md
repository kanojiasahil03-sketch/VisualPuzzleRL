# VisualPuzzleRL — Project Phases

Status: `[x]` completed, `[~]` in progress, `[ ]` planned, `[-]` deferred.

## Phase 1 — Irregular puzzle generation `[x]`
- Real-image input.
- Simulated irregular cuts.
- Exact target piece count.
- Piece images, masks, metadata, and true adjacency.

## Phase 2 — Candidate generation `[x]`
- 66 unordered candidate pairs for 12 pieces.
- Handcrafted compatibility features.
- Candidate ranking.
- Bbox adjacency added.

Important: bbox is now classified as privileged.

## Phase 3 — Graph memory `[x]`
- Degree tracking.
- Connected-component tracking.
- Accepted-edge storage.
- Same-component checks.

## Phase 4 — MaskablePPO environment `[x]`
- Multi-puzzle environment.
- Action masking.
- Wrong-budget reward logic.
- Greedy and PPO evaluation.

Historical best solve rate: approximately 0.96 under one specific reward configuration.

## Phase 5 — Feature MLP `[x]`
- Six handcrafted inputs.
- BCE training.
- Aggregate test AUC: 0.9528.
- Strong separation but no assembly improvement over handcrafted ranking.

## Phase 6 — Whole-piece visual context `[x]`
- Mask-aware preprocessing.
- Frozen ResNet18.
- Mean global context.
- Pairwise compatibility MLP.

Result:
- AUC: 0.7047.
- Precision@T: 0.560.
- Separation: +0.1259.

Interpretation: broad visual context is learned, but exact boundary compatibility is weak.

## Phase 7 — Stabilisation and documentation `[~]`
- Add documentation files.
- Commit Stage 6 baseline safely.
- Create a dedicated branch.
- Record exact model and dataset versions.

## Phase 8 — Source-image split audit `[ ]`
- Count unique source images.
- Detect train/test overlap.
- Add validation split by source image.
- Regenerate data if leakage exists.

## Phase 9 — No-bbox ablation `[ ]`
Compare:
1. handcrafted with bbox
2. handcrafted without bbox
3. whole-piece visual context
4. no-bbox handcrafted plus visual context

## Phase 10 — Complementarity analysis `[ ]`
At top-T ranking per puzzle, measure:
- both correct
- handcrafted only correct
- visual only correct
- both wrong

## Phase 11 — Combined classifier `[ ]`
Input:
- non-privileged handcrafted features
- visual-context probability

Purpose: test whether the visual signal is complementary.

## Phase 12 — Boundary-aware visual context `[ ]`
- Audit all use of bbox and relative direction.
- Design visible-boundary extraction without original-layout leakage.
- Train a small boundary-focused model.
- Retain global puzzle context.

## Phase 13 — Boundary model evaluation `[ ]`
Compare all standalone compatibility methods.

## Phase 14 — PPO integration `[ ]`
Add the strongest non-privileged learned compatibility probability to PPO while keeping reward, dataset, masking, and hyperparameters fixed.

## Phase 15 — Larger dataset `[ ]`
Preferred target:
- more unique training source images
- separate validation sources
- 8–10 or more held-out test sources
- multiple cut seeds per image
- 40 or more test puzzles where practical

## Phase 16 — Final evaluation `[ ]`
- Compatibility metrics.
- Per-puzzle metrics.
- Bbox ablation.
- Visual-context ablation.
- End-to-end solve metrics.

## Phase 17 — Dissertation writing `[ ]`
- Problem statement.
- Related work.
- Dataset and generator.
- Baselines.
- Whole-piece visual experiment.
- Boundary-aware method.
- PPO integration.
- Results, limitations, and future work.

## Deferred `[-]`
- GNN.
- Set Transformer.
- Global attention.
- ViT fine-tuning.
- End-to-end PPO gradients through the visual encoder.
- Real photographed loose-piece dataset.
