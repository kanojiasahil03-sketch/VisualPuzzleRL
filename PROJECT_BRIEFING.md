# PROJECT BRIEFING: VisualPuzzleRL — Context-Aware RL for Jigsaw Puzzle Assembly

## Who I Am
Sahil Kanojia, MSc Electronics and Robotics, University of West London.
Dissertation supervised by Dr. Zhenxi Cui. Deadline: end July 2026.
Machine: Ubuntu 22.04 (hostname: alpha), CPU only (no GPU), username: sahil.
GitHub: kanojiasahil03-sketch/VisualPuzzleRL
Code location: ~/puzzle_rl/

## Project Goal
Build an RL-based system that solves physically cut irregular jigsaw puzzles.
The AI should understand puzzle context from piece appearances and make sequential placement decisions.
This targets robotic arm assembly — camera sees scattered pieces, AI decides placement order and positions.

## What Makes This Project Novel
1. Context-aware RL: Set Transformer extracts global puzzle understanding from pieces alone
2. Reference image used ONLY during encoder training (privileged information), never by RL agent
3. Sequential graph construction policy — RL builds puzzle incrementally
4. Model-based planning potential — graph environment is a perfect world model

## Architecture (implemented and tested)

LAYER 1 — Representation Learning:
  Piece encoder: CNN (3 conv layers + 2 ResBlocks) -> 256-dim embedding
  Reference encoder: CNN -> 256-dim + spatial map
  Training: contrastive alignment (NT-Xent + local alignment + edge prediction)
  Reference image used ONLY here, never fed to RL agent
  Two versions trained:
    v1: loss 2.24 -> 1.42 (30 epochs, no augmentation)
    v2: loss 1.39 -> 0.95 (30 epochs, with augmentation: brightness, noise, colour jitter, shadow borders)

LAYER 2 — Context Model:
  Set Transformer (SAB blocks + PMA pooling) -> Z_global (256-dim)
  Permutation invariant over piece set
  Z_global = latent puzzle context derived from pieces alone

LAYER 3 — RL Agent:
  MaskablePPO (from sb3-contrib)
  State: Z_global + graph_state + piece_ctx + colour_gradients
  Action: MultiDiscrete([n_pieces, GRID_SIZE*GRID_SIZE*N_ROT_BINS])
  Action masking enforced — zero invalid actions throughout all training

LAYER 4 — Graph Environment:
  8x8 grid, 8 rotation bins (45-degree steps)
  Dual graph: placed pieces + candidate compatibility
  Deterministic dynamics — can be used as world model for planning

## Tool Usage Policy
  OpenCV: ONLY for piece detection/segmentation from photos (preprocessing)
  NOT used for: placement decisions, piece matching, puzzle solving
  SB3/sb3-contrib: standard RL library (like PyTorch for neural networks)
  Everything else: our own trained models and code

## File Structure

~/puzzle_rl/src/stage4_context_rl/
  encoders/
    piece_encoder.py          — CNN+ResBlocks, 64x64 -> 256-dim
    reference_encoder.py      — CNN+ResBlocks, 256x256 -> 256-dim+spatial
    contrastive_trainer.py    — original trainer (slow, cuts on the fly)
    fast_trainer.py           — fast trainer (loads from precut .npz files)
  context/
    set_transformer.py        — SAB+PMA -> Z_global, ContextModel wrapper
  environment/
    puzzle_graph_env.py       — GraphState, PuzzleGraphEnv, action masking
  agent/
    ppo_agent.py              — superseded by train.py
  simple_cutter.py            — fast irregular polygon cuts (no Voronoi, no scipy)
  pregenerate.py              — pre-cut 812 puzzles to data/precut/
  train.py                    — MaskablePPO training with curriculum
  train_ablation.py           — context ablation (Z_global zeroed)
  run_exp6.py                 — 1M step experiment
  run_9piece.py               — 9-piece with/without context
  evaluate.py                 — clean evaluation: random vs oracle vs PPO
  solve_real.py               — real image solver (PPO-based, not working well)
  solve_real_encoder.py       — encoder matching solver (partial results)
  solve_real_combined.py      — combined matching (partial results)
  solve_context.py            — context-based solver (not working well)

~/puzzle_rl/src/stage2_irregular/
  solve_real_orb.py           — ORB + PPO real solver (BEST real results: 9/10, 10/10, 16/16)
  segment_v2.py               — piece segmentation using OpenCV
  segment_pieces.py           — earlier segmentation
  reference_matcher.py        — reference image matching
  graph_env.py                — graph environment for irregular pieces
  train_graph_v3.py           — best synthetic agent (87.4% at 25p)

~/puzzle_rl/src/stage4_context_rl/data/
  train_images/               — 203 training images
  precut/                     — 812 pre-generated .npz files (9 pieces each)

~/puzzle_rl/src/stage4_context_rl/models/
  encoders/                   — v1 encoder weights
  encoders_v2/                — v2 encoder weights (augmented, better)
  ppo/stage_0_4p/             — baseline PPO
  ppo_exp1_lr1e4/             — experiment 1 (LR=1e-4)
  ppo_exp2_clip015/           — experiment 2 (clip=0.15)
  ppo_exp3_posreward/         — experiment 3 (position reward)
  ppo_ablation_no_context/    — context ablation
  ppo_exp5_rotreward/         — experiment 5 (rotation reward) BEST 4-piece
  ppo_exp6_1M/                — 1M steps experiment
  ppo_encoderv2/              — encoder v2 PPO BEST OVERALL
  ppo_9p_with_context/        — 9-piece with context
  ppo_9p_no_context/          — 9-piece without context

## All Experimental Results

### Hyperparameter Experiments (4 pieces, 500k steps each)

Experiment  | Change              | Accuracy | Cell Err | Rot Err | Adj   | KL    | Finding
Baseline    | LR=3e-4, clip=0.2   | 0.000    | -        | -       | 0.698 | 0.44  | Reward misaligned
Exp 1       | LR=1e-4             | 0.000    | -        | -       | 0.584 | 0.102 | Stability != accuracy
Exp 2       | LR=1e-4, clip=0.15  | 0.000    | -        | -       | 0.602 | 0.076 | Stability != accuracy
Exp 3       | + position reward   | 0.125    | 4.075    | 3.000   | 0.543 | -     | Reward design critical
Ablation    | - context (Z=0)     | 0.142    | 4.067    | 1.850   | 0.575 | -     | Context NOT helpful at 4p
Exp 5       | + rotation reward   | 0.175    | 3.967    | 1.900   | 0.663 | -     | Best 4p result (v1 encoder)
Exp 6       | 1M steps            | 0.167    | 4.025    | 2.683   | 0.667 | -     | More training doesnt help
Encoder v2  | augmented encoder   | 0.258    | 3.908    | 1.067   | 0.560 | -     | Best overall 4p result

### 9-Piece Scaling (750k steps, 200 episodes evaluation)

Setting              | Accuracy | Cell Err | Rot Err | Adjacency
9p WITH context      | 0.059    | 3.504    | 1.956   | 0.726
9p WITHOUT context   | 0.034    | 3.727    | 1.364   | 0.715

### Stage 2 Real Pipeline Results (for comparison)
solve_real_orb.py using ORB + reference matching:
  menu_reference: 9/10 pieces correctly placed
  pizza_reference: 10/10 pieces correctly placed
  munchiez_reference: 16/16 pieces correctly placed
This pipeline uses OpenCV ORB features + RANSAC homography (classical CV, not RL)

### Key Scientific Findings
1. Reward misalignment was root cause of 0.000 accuracy — agents optimized adjacency/colour without learning position
2. Position reward (Manhattan distance to true cell) was the critical fix enabling non-zero accuracy
3. Context (Z_global) does NOT help at 4-piece scale — too few pieces for meaningful context
4. Context DOES help at 9-piece scale — accuracy nearly doubles (0.034 -> 0.059)
5. Per-step accuracy increases monotonically (Step 1->9), proving graph state provides implicit sequential context
6. Training plateau is design-limited, not optimization-limited (1M steps = no improvement over 500k)
7. Augmented encoder (v2) significantly improves all metrics (+47% accuracy, rotation error halved)
8. Context ablation verified clean (Z_global norm = 0.0000 when disabled, confirmed with controlled seed test)

### Reward Function (current)
position_reward = 1.0 - (manhattan_dist / max_dist) + 0.5 if exact
rotation_reward = clip(1.0 - rot_dist/(N_ROT_BINS/2), 0, 1)
reward = 0.3*position + 0.1*rotation + 0.25*adjacency + 0.15*colour + 0.2*progress

### PPO Configuration (current best)
learning_rate=1e-4, n_steps=2048, batch_size=64, n_epochs=10
gamma=0.99, gae_lambda=0.95, clip_range=0.15, ent_coef=0.01

### Evaluation Protocol (evaluate.py)
Compares three agents: Random, Oracle colour heuristic (privileged ref access), PPO
Metrics: piece accuracy, mean cell error, mean rotation error, final pixel similarity, adjacency, colour, per-step accuracy
All metrics computed OUTSIDE environment — environment only exposes raw pred/true gx/gy/rot in info dict

## What Works Well
- Encoder contrastive training (v1 and v2)
- Set Transformer context extraction (Z_global)
- MaskablePPO with action masking (0 invalid actions across all experiments)
- Graph environment with dual graph state
- Evaluation framework (proper baselines, per-step analysis)
- Context ablation (verified clean)
- Synthetic pipeline end-to-end (cut -> train -> evaluate)
- Stage 2 real pipeline: ORB matching gets excellent results
- Piece segmentation using OpenCV (segment_v2.py, solve_real_orb.py detection code)

## What Does NOT Work
- Real-world PPO pipeline: PPO trained on synthetic fails on real torn paper (domain gap)
- Multiple solve_real scripts attempted — none produce good placement on real images
- 9-piece model crashes on real images (observation dimension mismatch)
- Segmentation without OpenCV is rough (background bleeding)
- PPO tries to do matching AND strategy simultaneously — too hard
- 8x8 grid may be wrong abstraction for irregular real pieces

## Root Cause Analysis of Real Pipeline Failure
1. PPO was asked to do TWO jobs: figure out WHERE piece goes + decide WHAT ORDER
   It should only decide order/strategy, matching should be separate
2. Encoder trained on clean synthetic cuts, fails on real torn paper with shadows/lighting
3. No mechanism to compare piece against reference patches during inference
4. Grid placement is too coarse for real irregular pieces

## What Needs To Be Done

### Priority 1: Redesign Real Pipeline
Split responsibilities:
  OpenCV: segment pieces from photo
  Encoder: match each piece to reference patches (WHERE does it go?)
  PPO: decide assembly ORDER and validate placements (STRATEGY)

### Priority 2: Model-Based Planning
The graph environment IS a perfect world model (deterministic dynamics).
Currently unused for planning. Should add:
  PPO proposes candidate actions -> simulate in graph env -> pick best outcome
  This reduces sample complexity dramatically

### Priority 3: Bridge Sim-to-Real Gap
  Encoder v2 (augmented) helps but not enough for real images
  Options: more augmentation, fine-tune on real pieces, domain adaptation

### Priority 4: Dissertation Writing
  All synthetic results are solid and publishable
  Need: Method chapter, Results chapter, Discussion
  Due end July 2026

## Stage 2 Existing Real Pipeline (reference for what works)
The solve_real_orb.py pipeline that achieved 9/10, 10/10, 16/16:
  Step 1: OpenCV HSV thresholding detects pieces on wooden table
  Step 2: Contour detection + convex hull for each piece
  Step 3: ORB feature matching: each piece vs reference image
  Step 4: RANSAC homography estimates position + rotation
  Step 5: Colour fallback for pieces with few ORB matches
  Step 6: Visualize reconstruction
This is classical CV — no RL. But piece detection code is reusable.

## Test Images Available
~/puzzle_rl/data/test_images/
  backstory_reference.jpeg — magazine article (complete page)
  backstory_pieces.jpeg — same article torn into ~10 pieces on dark table
  menu_reference.jpeg, menu_pieces.jpeg — restaurant menu
  pizza_reference.jpeg, pizza_pieces.jpeg — pizza box
  munchiez_reference.jpeg, munchiez_pieces.jpeg — Munchiez menu (16 pieces)

## Important Constraints
- CPU only (no GPU on machine alpha)
- OpenCV allowed ONLY for piece detection/segmentation
- No pretrained VLM/CLIP models — contribution must be our own trained models
- SB3/sb3-contrib is acceptable (standard RL library)
- All code must be reproducible
- One-variable-at-a-time experimental methodology
- Files written using: python3 - << 'PYEOF' ... PYEOF (heredoc pattern)

## My Working Style
- Short, direct responses preferred
- Bullet points and runnable code blocks
- Step-by-step with output verification at each stage
- One experiment at a time, compare results
- Commit to GitHub regularly
- Prefer simple solutions over complex ones
