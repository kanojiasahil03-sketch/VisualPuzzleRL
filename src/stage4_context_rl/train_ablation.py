"""
train_ablation.py — Train PPO WITHOUT context (Z_global zeroed out).
Same everything else. Compares against full context version.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from sb3_contrib.common.wrappers import ActionMasker

from encoders.piece_encoder import PieceEncoder
from context.set_transformer import ContextModel
from environment.puzzle_graph_env import PuzzleGraphEnv
from train import PuzzleFeatureExtractor, PPO_KWARGS, PuzzleMetricsCallback

def main():
    device = "cpu"
    pe = PieceEncoder(256)
    pe.load_state_dict(torch.load("models/encoders/piece_encoder_best.pt",
                                   map_location=device))
    pe.eval()
    for p in pe.parameters(): p.requires_grad = False
    cm = ContextModel(pe, 256)
    cm.eval()

    def make_env():
        e = PuzzleGraphEnv(
            "data/train_images", cm, n_pieces=4, device=device,
            use_context=False,  # KEY: context disabled
        )
        return ActionMasker(e, lambda ev: ev.get_action_masks())

    out_dir = "models/ppo_ablation_no_context/stage_0_4p"
    os.makedirs(out_dir, exist_ok=True)

    env    = DummyVecEnv([make_env for _ in range(4)])
    env    = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)
    ev_env = DummyVecEnv([make_env])
    ev_env = VecNormalize(ev_env, norm_obs=True, norm_reward=False, training=False)

    policy_kwargs = dict(
        features_extractor_class=PuzzleFeatureExtractor,
        features_extractor_kwargs=dict(features_dim=512, n_pieces=4),
        net_arch=dict(pi=[256,128], vf=[256,128]),
    )

    model = MaskablePPO(
        "MlpPolicy", env,
        policy_kwargs=policy_kwargs,
        tensorboard_log=os.path.join(out_dir, "tb"),
        **PPO_KWARGS,
    )

    callbacks = [
        CheckpointCallback(50_000, out_dir, "ppo_nocontext_4p"),
        MaskableEvalCallback(ev_env, best_model_save_path=out_dir,
                             eval_freq=25_000, n_eval_episodes=10, verbose=1),
        PuzzleMetricsCallback(4, 0),
    ]

    print("\n" + "="*50)
    print("  ABLATION: PPO without Z_global context")
    print("  500k steps | 4 pieces | everything else same")
    print("="*50 + "\n")

    model.learn(500_000, callback=callbacks, progress_bar=True)
    model.save(os.path.join(out_dir, "ppo_4p_final.zip"))
    env.save(os.path.join(out_dir, "vecnorm_4p.pkl"))
    print("Done.")

if __name__ == "__main__":
    main()
