"""
train.py

Production-stable training pipeline for context-aware puzzle RL.

Uses:
  - MaskablePPO (sb3-contrib) — enforces valid action constraints
  - VecNormalize — observation normalisation
  - Curriculum scheduler — advances stages on reward threshold
  - TensorBoard logging — full metrics
  - Automatic checkpointing

Run:
  # Phase 1: train encoders first
  python3 encoders/contrastive_trainer.py \
      --image_dir data/train_images \
      --out_dir models/encoders \
      --epochs 50

  # Phase 2: train PPO agent
  python3 train.py \
      --image_dir data/train_images \
      --encoder_dir models/encoders
"""

import os, sys, argparse, numpy as np
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

import torch
import torch.nn as nn
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from sb3_contrib.common.maskable.utils import get_action_masks
from sb3_contrib.common.wrappers import ActionMasker

from encoders.piece_encoder import PieceEncoder
from context.set_transformer import ContextModel
from environment.puzzle_graph_env import (
    PuzzleGraphEnv, EMBED_DIM, MAX_PIECES, GRID_SIZE,
    N_ROT_BINS, N_PLACEMENTS
)

# ─────────────────────────────────────────
# Curriculum config
# ─────────────────────────────────────────

CURRICULUM = [4, 9, 16, 25, 50, 100]

TIMESTEPS = {
    4:   500_000,
    9:   750_000,
    16:  1_000_000,
    25:  1_500_000,
    50:  2_000_000,
    100: 3_000_000,
}

# Minimum mean reward to advance to next stage
PROMOTION_THRESHOLD = {
    4:  0.6,
    9:  0.5,
    16: 0.45,
    25: 0.4,
    50: 0.35,
}

PPO_KWARGS = dict(
    learning_rate  = 1e-4,   # kept from Exp 1 (proven better)
    n_steps        = 2048,
    batch_size     = 64,
    n_epochs       = 10,
    gamma          = 0.99,
    gae_lambda     = 0.95,
    clip_range     = 0.15,   # EXPERIMENT 2: reduced from 0.2
    ent_coef       = 0.01,
    vf_coef        = 0.5,
    max_grad_norm  = 0.5,
    verbose        = 1,
)


# ─────────────────────────────────────────
# Feature extractor
# ─────────────────────────────────────────

class PuzzleFeatureExtractor(BaseFeaturesExtractor):
    """
    Processes flat observation into rich feature vector.
    Splits obs into: Z_global | graph_state | piece_ctx | colours
    Applies attention between Z_global and piece embeddings.
    """

    def __init__(self, observation_space, features_dim=512, n_pieces=4):
        super().__init__(observation_space, features_dim)
        self.n_pieces   = n_pieces
        self.z_dim      = EMBED_DIM
        self.graph_dim  = MAX_PIECES * 4 + GRID_SIZE * GRID_SIZE
        self.ctx_dim    = n_pieces * EMBED_DIM
        self.colour_dim = n_pieces * 6

        # Z_global projection
        self.z_proj = nn.Sequential(
            nn.Linear(EMBED_DIM, 256), nn.ReLU(inplace=True),
            nn.Linear(256, 128),       nn.ReLU(inplace=True),
        )

        # Graph state MLP
        self.graph_proj = nn.Sequential(
            nn.Linear(self.graph_dim, 256), nn.ReLU(inplace=True),
            nn.Linear(256, 128),            nn.ReLU(inplace=True),
        )

        # Piece context attention
        self.attn_q = nn.Linear(128, 64)
        self.attn_k = nn.Linear(EMBED_DIM, 64)
        self.attn_v = nn.Linear(EMBED_DIM, 128)

        # Colour MLP
        self.colour_proj = nn.Sequential(
            nn.Linear(self.colour_dim, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 64),              nn.ReLU(inplace=True),
        )

        # Fusion
        self.fusion = nn.Sequential(
            nn.Linear(128+128+128+64, 512), nn.ReLU(inplace=True),
            nn.Linear(512, features_dim),   nn.ReLU(inplace=True),
        )

    def forward(self, obs):
        B      = obs.shape[0]
        z_end  = self.z_dim
        g_end  = z_end  + self.graph_dim
        c_end  = g_end  + self.ctx_dim
        co_end = c_end  + self.colour_dim

        z_global    = obs[:, :z_end]
        graph_state = obs[:, z_end:g_end]
        piece_ctx   = obs[:, g_end:c_end].reshape(B, self.n_pieces, EMBED_DIM)
        colours     = obs[:, c_end:co_end]

        z_feat = self.z_proj(z_global)
        g_feat = self.graph_proj(graph_state)

        # Attention: Z_global queries piece embeddings
        q      = self.attn_q(z_feat).unsqueeze(1)
        k      = self.attn_k(piece_ctx)
        v      = self.attn_v(piece_ctx)
        w      = torch.einsum("bid,bjd->bij", q, k) / (64**0.5)
        w      = torch.softmax(w, dim=-1)
        p_feat = torch.einsum("bij,bjd->bid", w, v).squeeze(1)

        c_feat = self.colour_proj(colours)

        return self.fusion(torch.cat([z_feat, g_feat, p_feat, c_feat], dim=1))


# ─────────────────────────────────────────
# Logging callback
# ─────────────────────────────────────────

class PuzzleMetricsCallback(BaseCallback):
    """
    Logs per-step metrics to TensorBoard:
      - invalid action rate
      - adjacency reward trend
      - placement entropy
      - graph completeness
      - curriculum stage
    """

    def __init__(self, n_pieces, stage, verbose=0):
        super().__init__(verbose)
        self.n_pieces       = n_pieces
        self.stage          = stage
        self.ep_completions = []
        self.ep_adj_rewards = []
        self.invalid_count  = 0
        self.total_steps    = 0

    def _on_step(self):
        self.total_steps += 1
        infos = self.locals.get("infos", [])
        for info in infos:
            if "error" in info:
                self.invalid_count += 1
            if "adj_reward" in info:
                self.ep_adj_rewards.append(info["adj_reward"])
            if "colour_reward" in info:
                if not hasattr(self, "ep_colour_rewards"):
                    self.ep_colour_rewards = []
                self.ep_colour_rewards.append(info["colour_reward"])
            if "placed" in info and "total" in info and info["total"] > 0:
                self.ep_completions.append(
                    info["placed"] / info["total"]
                )
            if "final_pixel_similarity" in info:
                if not hasattr(self, "ep_final_sims"):
                    self.ep_final_sims = []
                self.ep_final_sims.append(info["final_pixel_similarity"])
        return True

    def _on_rollout_end(self):
        # Invalid action rate — should be near 0 with masking
        if self.total_steps > 0:
            self.logger.record(
                "puzzle/invalid_action_rate",
                self.invalid_count / self.total_steps
            )

        if self.ep_adj_rewards:
            self.logger.record(
                "puzzle/mean_adjacency_reward",
                np.mean(self.ep_adj_rewards[-50:])
            )

        if self.ep_completions:
            self.logger.record(
                "puzzle/mean_completion",
                np.mean(self.ep_completions[-50:])
            )
        if hasattr(self, "ep_colour_rewards") and self.ep_colour_rewards:
            self.logger.record(
                "puzzle/mean_colour_reward",
                np.mean(self.ep_colour_rewards[-50:])
            )
        if hasattr(self, "ep_final_sims") and self.ep_final_sims:
            self.logger.record(
                "puzzle/mean_final_similarity",
                np.mean(self.ep_final_sims[-50:])
            )

        self.logger.record("curriculum/n_pieces", self.n_pieces)
        self.logger.record("curriculum/stage",    self.stage)

        # Reset per-rollout counters
        self.invalid_count = 0
        self.total_steps   = 0


# ─────────────────────────────────────────
# Curriculum scheduler
# ─────────────────────────────────────────

class CurriculumScheduler:
    """
    Advances curriculum stage when mean reward exceeds threshold.
    Does NOT auto-advance — logs promotion readiness.
    Manual advancement via --start_stage flag.
    """

    def __init__(self, n_pieces, threshold):
        self.n_pieces  = n_pieces
        self.threshold = threshold
        self.ready     = False

    def check(self, mean_reward):
        if mean_reward >= self.threshold and not self.ready:
            self.ready = True
            print(f"\n{'='*55}")
            print(f"  PROMOTION READY: {self.n_pieces}p → next stage")
            print(f"  mean_reward={mean_reward:.4f} >= {self.threshold}")
            print(f"  Run with --start_stage to advance")
            print(f"{'='*55}\n")


# ─────────────────────────────────────────
# Single stage training
# ─────────────────────────────────────────

def train_stage(
    n_pieces, stage_idx, image_dir, context_model,
    out_dir, device, prev_model_path=None
):
    stage_dir = os.path.join(out_dir, f"stage_{stage_idx}_{n_pieces}p")
    os.makedirs(stage_dir, exist_ok=True)

    # Build environments
    def make_env():
        env = PuzzleGraphEnv(
            image_dir=image_dir,
            context_model=context_model,
            n_pieces=n_pieces,
            device=device,
        )
        return ActionMasker(env, lambda e: e.get_action_masks())

    # Use DummyVecEnv for MaskablePPO compatibility
    n_envs  = 4 if n_pieces <= 16 else 2
    env     = DummyVecEnv([make_env for _ in range(n_envs)])
    ev_env  = DummyVecEnv([make_env])

    # Observation normalisation
    env     = VecNormalize(env,     norm_obs=True, norm_reward=True, clip_obs=10.0)
    ev_env  = VecNormalize(ev_env,  norm_obs=True, norm_reward=False, training=False)

    policy_kwargs = dict(
        features_extractor_class=PuzzleFeatureExtractor,
        features_extractor_kwargs=dict(
            features_dim=512,
            n_pieces=n_pieces,
        ),
        net_arch=dict(pi=[256, 128], vf=[256, 128]),
    )

    steps = TIMESTEPS[n_pieces]

    if prev_model_path and os.path.exists(prev_model_path):
        print(f"  Loading weights: {prev_model_path}")
        model = MaskablePPO.load(prev_model_path, env=env)
        model.learning_rate = 1e-4  # lower LR for fine-tuning
    else:
        model = MaskablePPO(
            "MlpPolicy",
            env,
            policy_kwargs=policy_kwargs,
            tensorboard_log=os.path.join(stage_dir, "tb"),
            **PPO_KWARGS,
        )

    scheduler = CurriculumScheduler(
        n_pieces,
        PROMOTION_THRESHOLD.get(n_pieces, 0.35)
    )

    callbacks = [
        CheckpointCallback(
            save_freq=max(steps//10, 25_000),
            save_path=stage_dir,
            name_prefix=f"ppo_{n_pieces}p",
        ),
        MaskableEvalCallback(
            ev_env,
            best_model_save_path=stage_dir,
            eval_freq=max(steps//20, 15_000),
            n_eval_episodes=10,
            verbose=1,
        ),
        PuzzleMetricsCallback(n_pieces, stage_idx),
    ]

    print(f"\n{'='*55}")
    print(f"  Stage {stage_idx+1}/{len(CURRICULUM)} | {n_pieces} pieces")
    print(f"  Timesteps : {steps:,}")
    print(f"  Envs      : {n_envs}")
    print(f"  Promote   : mean_reward >= {PROMOTION_THRESHOLD.get(n_pieces,0.35)}")
    print(f"  Output    : {stage_dir}")
    print(f"{'='*55}\n")

    model.learn(
        steps,
        callback=callbacks,
        progress_bar=True,
        reset_num_timesteps=(prev_model_path is None),
    )

    # Save model + normalisation stats
    save_path  = os.path.join(stage_dir, f"ppo_{n_pieces}p_final.zip")
    stats_path = os.path.join(stage_dir, f"vecnorm_{n_pieces}p.pkl")
    model.save(save_path)
    env.save(stats_path)
    print(f"  Model : {save_path}")
    print(f"  Stats : {stats_path}")

    return save_path, stats_path


# ─────────────────────────────────────────
# Main
# ─────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image_dir",    required=True)
    p.add_argument("--encoder_dir",
        default=os.path.join(BASE, "models/encoders"))
    p.add_argument("--out_dir",
        default=os.path.join(BASE, "models/ppo"))
    p.add_argument("--start_stage",  type=int, default=0)
    p.add_argument("--end_stage",    type=int, default=0)
    p.add_argument("--prev_model",   default=None)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load piece encoder
    pe       = PieceEncoder(256).to(device)
    enc_path = os.path.join(args.encoder_dir, "piece_encoder_best.pt")
    if os.path.exists(enc_path):
        pe.load_state_dict(torch.load(enc_path, map_location=device))
        print(f"Loaded encoder: {enc_path}")
    else:
        print("No pretrained encoder — using random init")

    # Freeze encoder — RL does not update perception
    pe.eval()
    for param in pe.parameters():
        param.requires_grad = False

    cm = ContextModel(pe, embed_dim=256).to(device)
    cm.eval()

    os.makedirs(args.out_dir, exist_ok=True)
    prev_path = args.prev_model

    for stage_idx, n_pieces in enumerate(CURRICULUM):
        if stage_idx < args.start_stage:
            candidate = os.path.join(
                args.out_dir,
                f"stage_{stage_idx}_{n_pieces}p",
                f"ppo_{n_pieces}p_final.zip"
            )
            if os.path.exists(candidate):
                prev_path = candidate
            continue
        if stage_idx > args.end_stage:
            break

        prev_path, _ = train_stage(
            n_pieces=n_pieces,
            stage_idx=stage_idx,
            image_dir=args.image_dir,
            context_model=cm,
            out_dir=args.out_dir,
            device=device,
            prev_model_path=prev_path,
        )

    print(f"\nDone. Final model: {prev_path}")


if __name__ == "__main__":
    main()
