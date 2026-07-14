# Stage 5 — Relational Graph-Based RL for Jigsaw Puzzle Assembly

## Research Question

> Does a relational graph-construction action space improve puzzle assembly
> compared with coordinate-based placement?

## Core Idea

Stage 4 used `(piece, grid_cell, rotation)` — the agent predicted absolute
coordinates. Stage 5 reformulates assembly as **graph construction**:

```
Action = (piece_to_place, anchor_piece, anchor_side, rotation)
```

The puzzle grows by connecting pieces to already-placed pieces, mirroring
how humans solve puzzles relationally rather than by memorising positions.

## Architecture

```
Piece Embeddings (synthetic / CNN encoder)
         │
    Edge Embeddings (4 per piece: T, R, B, L)
         │
    Assembly Graph (grows each step)
         │
    Flat observation → MaskablePPO
         │
    Connection Decision
```

### Action Space

`Discrete(N × N × 4 × 4)` with full action masking:

| Dimension    | Meaning                          |
|-------------|----------------------------------|
| piece       | Which unplaced piece to add      |
| anchor      | Which placed piece to attach to  |
| anchor_side | Which side of anchor (T/R/B/L)   |
| rotation    | Rotation of new piece (0°–270°)  |

### Reward (3 components only)

| Component          | Value  | Trigger                     |
|-------------------|--------|-----------------------------|
| Edge match        | +1.0   | Correct neighbour placed    |
| Edge mismatch     | −0.5   | Wrong piece/rotation        |
| Connectivity      | +0.3   | Piece connects to graph     |
| Completion bonus  | +5.0×a | All placed (a = accuracy)   |

### Key Design Decisions

- **First piece auto-placed** at (0,0) — RL starts from step 1
- **Discrete action space** (not MultiDiscrete) — enables precise per-action masking
- **Synthetic edge embeddings** for v1 — matching edges have ~0.85 cosine sim
- **No candidate_side** — inferred from rotation, keeps action space smaller

## Usage

### Install dependencies

```bash
pip install stable-baselines3 sb3-contrib gymnasium numpy torch --break-system-packages
```

### Train (2×2 puzzle)

```bash
cd src/stage5_relational_rl
python train_stage5.py --grid 2 --steps 200000 --tag 2x2_first
```

### Train (3×3 puzzle)

```bash
python train_stage5.py --grid 3 --steps 1000000 --tag 3x3_first
```

### Evaluate

```bash
python evaluate_stage5.py --model logs_stage5/2x2_first/final_model --grid 2 --episodes 100 --trace
```

## File Structure

```
stage5_relational_rl/
├── env/
│   ├── __init__.py
│   ├── puzzle_generator.py       # Synthetic puzzle + edge embeddings
│   └── relational_puzzle_env.py  # Gymnasium env with action masking
├── models/
│   ├── __init__.py
│   └── edge_encoder.py           # MLP (v1) and CNN (v2) edge encoders
├── train_stage5.py               # MaskablePPO training
├── evaluate_stage5.py            # Evaluation + assembly traces
└── README.md
```

## Comparison with Stage 4

| Aspect          | Stage 4                  | Stage 5                         |
|----------------|--------------------------|----------------------------------|
| Action          | (piece, cell, rotation)  | (piece, anchor, side, rotation)  |
| Formulation     | Coordinate prediction    | Graph construction               |
| Human-like?     | No                       | Yes — relational reasoning       |
| Action masking  | Grid occupancy           | Graph connectivity + occupancy   |
| State           | Grid + embeddings        | Assembly graph + embeddings      |

## Future Work (not in v1)

- GNN (GraphSAGE/GAT) for graph-level state encoding
- Hierarchical RL (high-level: piece+anchor, low-level: side+rotation)
- CNN edge encoder on real piece images
- Working memory for failed attempts
- Curriculum: 4 → 9 → 16 → 25 pieces
- Sim-to-real transfer evaluation
