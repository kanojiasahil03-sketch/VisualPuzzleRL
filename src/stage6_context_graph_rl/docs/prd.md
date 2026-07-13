# VisualPuzzleRL — Product Requirements Document

## Project title
**Context-Aware Reinforcement Learning for Irregular Shape Jigsaw Puzzle Assembly**

## Vision
Build a puzzle-solving system that learns visual and structural context from irregular puzzle-piece images and uses graph-aware reinforcement learning to assemble the puzzle sequentially.

The final system must not rely on square-grid assumptions, commercial jigsaw tabs or holes, the solved reference image during inference, ground-truth adjacency during inference, or original source-image coordinates during inference.

## Core research question
Can learned visual context, combined with graph state and reinforcement learning, improve sequential assembly of irregular, non-interlocking puzzle pieces beyond handcrafted compatibility heuristics?

## Input
- A set of irregular puzzle-piece RGB/RGBA images.
- A mask for each piece.
- No solved reference image during inference.
- No original coordinates during inference.
- No true adjacency during inference.

## Output
- A sequence of accepted pairwise piece connections.
- A final adjacency graph.
- Correctness and solve metrics.

## Primary goals
1. Generate simulated irregular-cut puzzle datasets from real images.
2. Learn visual compatibility directly from piece pixels.
3. Preserve global puzzle context through a puzzle-level representation.
4. Use graph-aware MaskablePPO as the main sequential decision-maker.
5. Evaluate on unseen puzzles and unseen source images.
6. Compare learned context against handcrafted and privileged baselines.

## Out of scope
- Square-grid-only solving.
- Commercial tab-and-hole jigsaws.
- Reference-image use during final inference.
- Original bbox coordinates during final inference.
- true_edges as policy input.
- Large GNN, ViT, or transformer systems before the core pipeline is complete.

## Current dataset
- 50 training puzzles.
- 10 test puzzles.
- 12 pieces per puzzle.
- 66 unordered candidate pairs per puzzle.
- Real source images with simulated irregular cuts.

## Current system
- Irregular-cut puzzle generator.
- Candidate generator.
- Handcrafted compatibility features.
- Graph memory.
- Action masking.
- Multi-puzzle MaskablePPO environment.
- Greedy baseline.
- Feature-based MLP classifier.
- Whole-piece visual-context model using frozen ResNet18.
- Evaluation scripts.

## Current baseline results

| Method | Aggregate AUC | Precision@T | Recall@T | Separation |
|---|---:|---:|---:|---:|
| Hand-designed score | 0.9506 | 0.872 | 0.872 | +0.2131 |
| Feature MLP | 0.9528 | 0.860 | 0.860 | +0.6531 |
| Whole-piece visual context | 0.7047 | 0.560 | 0.560 | +0.1259 |

Historical PPO results include a best solve rate of approximately 0.96 under one wrong-budget configuration. Later classifier-feature experiments produced approximately 0.80 for PPO and greedy. These results must remain labelled by their exact configuration.

## Functional requirements
1. Load piece images and masks.
2. Generate all candidate pairs.
3. Compute non-privileged compatibility features.
4. Maintain an accepted-edge graph.
5. Mask invalid actions.
6. Let PPO choose the next candidate edge.
7. Use ground truth only for supervision, reward, and evaluation.
8. Save models and reproducible results.

## Success criteria
Minimum defensible success:
- A working non-privileged visual-context component.
- Strict train/test source-image separation.
- A clear comparison against handcrafted baselines.
- PPO remains the sequential decision-maker.
- Privileged and non-privileged results are clearly separated.

Preferred success:
- Learned visual or boundary-aware context improves AUC, Precision@T, solve rate, or wrong-edge count.

## Final deliverables
- Source code.
- Dataset generation scripts.
- Trained models.
- Evaluation scripts.
- Result tables and figures.
- Dissertation.
- Project documentation.

## Intended contribution
A graph-aware RL framework that combines local visual compatibility, global puzzle context, sequential graph state, and MaskablePPO decision-making.
