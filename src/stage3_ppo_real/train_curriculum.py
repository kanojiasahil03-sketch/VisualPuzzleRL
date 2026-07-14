"""
train_curriculum.py

Master curriculum training script for all three PPO agents.
Trains bottom-up: PPO-3 → PPO-2 → PPO-1
Each agent trained across 6 curriculum stages: 4→9→16→25→50→100 pieces.

Usage:
    # Step 1: train PPO-3 (rotation)
    python3 train_curriculum.py --agent ppo3 \
        --image_dir src/stage3_ppo_real/data/train_images

    # Step 2: train PPO-2 (placement) with trained PPO-3
    python3 train_curriculum.py --agent ppo2 \
        --image_dir src/stage3_ppo_real/data/train_images \
        --ppo3 models/ppo3_curriculum/stage_0_4p/ppo3_4p_final.zip

    # Step 3: train PPO-1 (selector) with trained PPO-2 + PPO-3
    python3 train_curriculum.py --agent ppo1 \
        --image_dir src/stage3_ppo_real/data/train_images \
        --ppo2 models/ppo2_curriculum/stage_0_4p/ppo2_4p_final.zip \
        --ppo3 models/ppo3_curriculum/stage_0_4p/ppo3_4p_final.zip

    # Resume from a specific stage
    python3 train_curriculum.py --agent ppo3 \
        --image_dir src/stage3_ppo_real/data/train_images \
        --start_stage 2
"""

import os
import sys
import argparse
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import (
    EvalCallback, CheckpointCallback, BaseCallback
)

from networks.feature_extractors import PPO3Extractor, PPO2Extractor, PPO1Extractor
from envs.ppo3_rotation_env  import PPO3RotationEnv
from envs.ppo2_placement_env import PPO2PlacementEnv
from envs.ppo1_selector_env  import PPO1SelectorEnv


# ─────────────────────────────────────────
# Curriculum config
# ─────────────────────────────────────────

CURRICULUM = [4, 9, 16, 25, 50, 100]

TIMESTEPS = {
    'ppo3': {4: 300_000,  9: 500_000,  16: 750_000,
             25: 1_000_000, 50: 1_500_000, 100: 2_000_000},
    'ppo2': {4: 500_000,  9: 750_000,  16: 1_000_000,
             25: 1_500_000, 50: 2_000_000, 100: 3_000_000},
    'ppo1': {4: 300_000,  9: 500_000,  16: 750_000,
             25: 1_000_000, 50: 1_500_000, 100: 2_000_000},
}

LR = {'ppo3': 3e-4, 'ppo2': 3e-4, 'ppo1': 1e-4}
ENT = {'ppo3': 0.01, 'ppo2': 0.01, 'ppo1': 0.02}
N_ENVS = {'ppo3': 4, 'ppo2': 4, 'ppo1': 2}


# ─────────────────────────────────────────
# Logging callback
# ─────────────────────────────────────────

class StageCallback(BaseCallback):
    def __init__(self, agent, n_pieces, stage):
        super().__init__(verbose=0)
        self.agent    = agent
        self.n_pieces = n_pieces
        self.stage    = stage
        self.ep_rews  = []

    def _on_step(self):
        if self.locals.get('dones') is not None:
            for done, rew in zip(self.locals['dones'], self.locals['rewards']):
                if done:
                    self.ep_rews.append(float(rew))
        return True

    def _on_rollout_end(self):
        if self.ep_rews:
            self.logger.record(f'{self.agent}/stage',    self.stage)
            self.logger.record(f'{self.agent}/n_pieces', self.n_pieces)
            self.logger.record(f'{self.agent}/mean_rew', np.mean(self.ep_rews[-20:]))


# ─────────────────────────────────────────
# Environment factories
# ─────────────────────────────────────────

def make_env_fn(agent, image_dir, n_pieces, ppo2=None, ppo3=None):
    if agent == 'ppo3':
        return lambda: PPO3RotationEnv(image_dir, n_pieces)
    elif agent == 'ppo2':
        return lambda: PPO2PlacementEnv(image_dir, n_pieces, ppo3_model=ppo3)
    elif agent == 'ppo1':
        return lambda: PPO1SelectorEnv(image_dir, n_pieces,
                                        ppo2_model=ppo2, ppo3_model=ppo3)


def get_extractor(agent):
    return {
        'ppo3': PPO3Extractor,
        'ppo2': PPO2Extractor,
        'ppo1': PPO1Extractor,
    }[agent]


# ─────────────────────────────────────────
# Single stage training
# ─────────────────────────────────────────

def train_stage(agent, n_pieces, stage_idx, image_dir, out_dir,
                ppo2=None, ppo3=None, prev_path=None):

    stage_dir = os.path.join(out_dir, f'stage_{stage_idx}_{n_pieces}p')
    os.makedirs(stage_dir, exist_ok=True)

    policy_kwargs = dict(
        features_extractor_class=get_extractor(agent),
        features_extractor_kwargs=dict(features_dim=256),
        net_arch=dict(pi=[128], vf=[128]),
    )

    n_envs   = N_ENVS[agent]
    env_fn   = make_env_fn(agent, image_dir, n_pieces, ppo2, ppo3)
    env      = make_vec_env(env_fn, n_envs=n_envs)
    eval_env = make_vec_env(env_fn, n_envs=1)

    if prev_path and os.path.exists(prev_path):
        print(f"  Loading weights: {prev_path}")
        model = PPO.load(prev_path, env=env)
        model.learning_rate = LR[agent] * 0.3   # lower LR for fine-tuning
    else:
        model = PPO(
            'MlpPolicy', env,
            policy_kwargs=policy_kwargs,
            learning_rate=LR[agent],
            n_steps=512,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            ent_coef=ENT[agent],
            clip_range=0.2,
            verbose=1,
            tensorboard_log=os.path.join(stage_dir, 'tb'),
        )

    steps = TIMESTEPS[agent][n_pieces]

    callbacks = [
        CheckpointCallback(
            save_freq=max(steps // 10, 25_000),
            save_path=stage_dir,
            name_prefix=f'{agent}_{n_pieces}p',
        ),
        EvalCallback(
            eval_env,
            best_model_save_path=stage_dir,
            eval_freq=max(steps // 20, 15_000),
            n_eval_episodes=10,
            verbose=1,
        ),
        StageCallback(agent, n_pieces, stage_idx),
    ]

    print(f"\n{'='*58}")
    print(f"  {agent.upper()} | Stage {stage_idx+1}/{len(CURRICULUM)} | {n_pieces} pieces")
    print(f"  Timesteps : {steps:,}")
    print(f"  Output    : {stage_dir}")
    print(f"{'='*58}\n")

    model.learn(steps, callback=callbacks, progress_bar=True,
                reset_num_timesteps=(prev_path is None))

    save_path = os.path.join(stage_dir, f'{agent}_{n_pieces}p_final.zip')
    model.save(save_path)
    print(f"\n  Saved: {save_path}")
    return save_path


# ─────────────────────────────────────────
# Main
# ─────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--agent',       required=True, choices=['ppo3','ppo2','ppo1'])
    parser.add_argument('--image_dir',   required=True)
    parser.add_argument('--out_dir',     default=os.path.join(BASE_DIR, 'models'))
    parser.add_argument('--ppo2',        default=None, help='Trained PPO-2 path')
    parser.add_argument('--ppo3',        default=None, help='Trained PPO-3 path')
    parser.add_argument('--start_stage', type=int, default=0)
    parser.add_argument('--end_stage',   type=int, default=len(CURRICULUM)-1)
    args = parser.parse_args()

    agent_out = os.path.join(args.out_dir, f'{args.agent}_curriculum')
    os.makedirs(agent_out, exist_ok=True)

    # Load prerequisite models
    ppo2_model = PPO.load(args.ppo2) if args.ppo2 else None
    ppo3_model = PPO.load(args.ppo3) if args.ppo3 else None

    prev_path = None

    for stage_idx, n_pieces in enumerate(CURRICULUM):
        if stage_idx < args.start_stage:
            candidate = os.path.join(
                agent_out, f'stage_{stage_idx}_{n_pieces}p',
                f'{args.agent}_{n_pieces}p_final.zip'
            )
            if os.path.exists(candidate):
                prev_path = candidate
            continue
        if stage_idx > args.end_stage:
            break

        prev_path = train_stage(
            agent=args.agent,
            n_pieces=n_pieces,
            stage_idx=stage_idx,
            image_dir=args.image_dir,
            out_dir=agent_out,
            ppo2=ppo2_model,
            ppo3=ppo3_model,
            prev_path=prev_path,
        )

    print(f"\nDone. Final model: {prev_path}")


if __name__ == '__main__':
    main()
