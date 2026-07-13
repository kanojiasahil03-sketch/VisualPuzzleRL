# VisualPuzzleRL — Architecture

## System overview

```text
Real source image
        ↓
Irregular-cut puzzle generator
        ↓
Piece images + masks + metadata
        ↓
Candidate generation
        ↓
Visual and handcrafted compatibility
        ↓
Graph-aware MaskablePPO
        ↓
Sequentially accepted edges
        ↓
Final adjacency graph
```

## Repository

```text
~/puzzle_rl/src/stage6_context_graph_rl
```

## Main modules

### Puzzle generator
Produces irregular, non-interlocking pieces, masks, metadata, and true adjacency.

Ground truth is for supervision and evaluation only.

### Candidate generator
File: `candidate_generator.py`

Responsibilities:
- Load pieces.
- Generate all unordered candidate pairs.
- Compute compatibility features.
- Rank candidates.

Current handcrafted features:
- boundary score
- colour score
- texture score
- geometry score
- context score
- uncertainty
- bbox adjacency inside the current privileged final_score

Important: bbox adjacency uses original simulated-layout coordinates and is therefore privileged information.

### Graph memory
File: `graph_memory.py`

Responsibilities:
- Store accepted edges.
- Track degree.
- Track connected components.
- Support graph-state features and action masking.

### RL environment
Files:
- `puzzle_env.py`
- `multi_puzzle_env.py`

Responsibilities:
- Build observations.
- Apply masks.
- Execute candidate actions.
- Compute reward.
- Track correct and wrong connections.

Current observation size for 12 pieces:

```text
66 candidates × 13 features + 5 graph features = 863
```

### Feature MLP
File: `edge_classifier.py`

Input:
- boundary_score
- colour_score
- texture_score
- context_score
- geometry_score
- uncertainty

Role:
- Learned reweighting of handcrafted features.
- Strong baseline.
- Not a raw-pixel context model.

### Whole-piece visual context
File: `visual_context_model.py`

Pipeline:

```text
Piece image + mask
        ↓
Mask-aware preprocessing
        ↓
Frozen pretrained ResNet18
        ↓
512-d piece embedding
```

Global context:

```text
z_global = mean(z_1, ..., z_n)
```

Pair representation:

```text
[z_a, z_b, |z_a-z_b|, z_a*z_b, z_global]
```

Compatibility head:

```text
2560 → 256 → 64 → 1
```

Finding: whole-piece context learns meaningful signal but is weaker than boundary-aware handcrafted cues.

### Planned boundary-aware context
Goal: learn from visible boundary evidence without using original solved coordinates.

Safe direction:

```text
Piece RGB + visible mask boundary
        ↓
Boundary-focused encoder
        ↓
Boundary representation
```

Then:

```text
boundary A + boundary B + global context
        ↓
compatibility classifier
```

### MaskablePPO
PPO remains the main sequential decision-maker.

PPO may receive:
- compatibility scores
- graph state
- action mask
- progress and wrong-budget features

PPO must not receive:
- true_edges
- solved reference image
- original placement coordinates in the final method

## Training flow

### Supervised compatibility training

```text
Training puzzles
        ↓
Candidate pairs
        ↓
true_edges as labels
        ↓
Compatibility model
```

### PPO training

```text
Observation + graph state + action mask
        ↓
MaskablePPO
        ↓
Selected candidate
        ↓
Reward from correctness and progress
```

## Inference flow

```text
Unseen puzzle pieces
        ↓
Candidate generation
        ↓
Non-privileged compatibility features
        ↓
Graph-aware PPO
        ↓
Sequential adjacency decisions
```

## Baselines

```text
Privileged baseline:
handcrafted score with bbox

Non-privileged handcrafted baseline:
handcrafted score without bbox

Learned context baseline:
whole-piece visual context

Proposed method:
boundary-aware visual context + global context + graph-aware PPO
```

## Leakage boundary
Allowed:
- piece pixels
- piece masks
- visible geometry
- piece IDs for bookkeeping
- graph state
- true_edges for training labels, reward, and evaluation

Not allowed in final inference:
- original bbox position
- original centroids
- solved reference image
- true adjacency
- hidden placement transforms from metadata
