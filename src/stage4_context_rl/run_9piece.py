import os, sys, argparse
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

TOTAL_STEPS = 750_000
N_PIECES    = 9

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--use_context", type=int, default=1)
    args = p.parse_args()
    use_ctx = bool(args.use_context)
    tag     = "with_context" if use_ctx else "no_context"
    device  = "cpu"
    pe = PieceEncoder(256)
    pe.load_state_dict(torch.load("models/encoders/piece_encoder_best.pt", map_location=device))
    pe.eval()
    for param in pe.parameters(): param.requires_grad = False
    cm = ContextModel(pe, 256); cm.eval()
    def make_env():
        e = PuzzleGraphEnv("data/train_images", cm, n_pieces=N_PIECES, device=device, use_context=use_ctx)
        return ActionMasker(e, lambda ev: ev.get_action_masks())
    out_dir = f"models/ppo_9p_{tag}/stage_0_9p"
    os.makedirs(out_dir, exist_ok=True)
    env    = DummyVecEnv([make_env for _ in range(4)])
    env    = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)
    ev_env = DummyVecEnv([make_env])
    ev_env = VecNormalize(ev_env, norm_obs=True, norm_reward=False, training=False)
    policy_kwargs = dict(
        features_extractor_class=PuzzleFeatureExtractor,
        features_extractor_kwargs=dict(features_dim=512, n_pieces=N_PIECES),
        net_arch=dict(pi=[256,128], vf=[256,128]),
    )
    model = MaskablePPO("MlpPolicy", env, policy_kwargs=policy_kwargs,
                         tensorboard_log=os.path.join(out_dir, "tb"), **PPO_KWARGS)
    callbacks = [
        CheckpointCallback(100_000, out_dir, f"ppo_9p_{tag}"),
        MaskableEvalCallback(ev_env, best_model_save_path=out_dir,
                             eval_freq=50_000, n_eval_episodes=10, verbose=1),
        PuzzleMetricsCallback(N_PIECES, 0),
    ]
    print(f"9-PIECE EXPERIMENT: {tag.upper()}")
    print(f"Steps: {TOTAL_STEPS:,} | Context: {use_ctx}")
    model.learn(TOTAL_STEPS, callback=callbacks, progress_bar=True)
    model.save(os.path.join(out_dir, "ppo_9p_final.zip"))
    env.save(os.path.join(out_dir, "vecnorm_9p.pkl"))
    print("Done.")

if __name__ == "__main__":
    main()
