"""
train_v2.py - Training with new reward system.
Uses PuzzleEnvV2 with sharp position + strategy + geometry rewards.
"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from sb3_contrib.common.wrappers import ActionMasker
import torch.nn as nn
from encoders.piece_encoder import PieceEncoder
from context.set_transformer import ContextModel
from environment.puzzle_env_v2 import PuzzleEnvV2, EMBED_DIM, MAX_PIECES, GRID_SIZE, N_ROT_BINS

PPO_KWARGS = dict(
    learning_rate=1e-4, n_steps=2048, batch_size=64, n_epochs=10,
    gamma=0.99, gae_lambda=0.95, clip_range=0.15, ent_coef=0.01,
    vf_coef=0.5, max_grad_norm=0.5, verbose=1,
)

class PuzzleExtractorV2(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=512, n_pieces=4):
        super().__init__(observation_space, features_dim)
        self.n_pieces = n_pieces
        self.z_dim = EMBED_DIM
        self.graph_dim = MAX_PIECES*4+GRID_SIZE*GRID_SIZE
        self.ctx_dim = n_pieces*EMBED_DIM
        self.colour_dim = n_pieces*6
        self.type_dim = n_pieces*3
        self.z_proj = nn.Sequential(nn.Linear(EMBED_DIM,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU())
        self.graph_proj = nn.Sequential(nn.Linear(self.graph_dim,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU())
        self.attn_q = nn.Linear(128,64)
        self.attn_k = nn.Linear(EMBED_DIM,64)
        self.attn_v = nn.Linear(EMBED_DIM,128)
        self.colour_proj = nn.Sequential(nn.Linear(self.colour_dim,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU())
        self.type_proj = nn.Sequential(nn.Linear(self.type_dim,32),nn.ReLU())
        self.fusion = nn.Sequential(nn.Linear(128+128+128+64+32,512),nn.ReLU(),nn.Linear(512,features_dim),nn.ReLU())
    def forward(self, obs):
        B = obs.shape[0]
        z_end = self.z_dim; g_end = z_end+self.graph_dim
        c_end = g_end+self.ctx_dim; co_end = c_end+self.colour_dim
        t_end = co_end+self.type_dim
        z = self.z_proj(obs[:,:z_end])
        g = self.graph_proj(obs[:,z_end:g_end])
        ctx = obs[:,g_end:c_end].reshape(B,self.n_pieces,EMBED_DIM)
        q = self.attn_q(z).unsqueeze(1)
        k = self.attn_k(ctx); v = self.attn_v(ctx)
        w = torch.softmax(torch.einsum("bid,bjd->bij",q,k)/(64**0.5),dim=-1)
        p = torch.einsum("bij,bjd->bid",w,v).squeeze(1)
        c = self.colour_proj(obs[:,c_end:co_end])
        t = self.type_proj(obs[:,co_end:t_end])
        return self.fusion(torch.cat([z,g,p,c,t],dim=1))

class MetricsCallback(BaseCallback):
    def __init__(self, n_pieces, verbose=0):
        super().__init__(verbose)
        self.n_pieces = n_pieces
        self.ep_rewards = []; self.ep_correct = []; self.ep_types = []
    def _on_step(self):
        for info in self.locals.get("infos",[]):
            if "step_reward" in info: self.ep_rewards.append(info["step_reward"])
            if "pred_gx" in info and info.get("true_gx",-1)>=0:
                correct = (info["pred_gx"]==info["true_gx"] and info["pred_gy"]==info["true_gy"])
                self.ep_correct.append(float(correct))
            if "piece_type" in info: self.ep_types.append(info["piece_type"])
        return True
    def _on_rollout_end(self):
        if self.ep_rewards:
            self.logger.record("puzzle/mean_step_reward",np.mean(self.ep_rewards[-100:]))
        if self.ep_correct:
            self.logger.record("puzzle/piece_accuracy",np.mean(self.ep_correct[-100:]))
        if self.ep_types:
            recent = self.ep_types[-100:]
            self.logger.record("puzzle/corner_frac",sum(1 for t in recent if t=="corner")/len(recent))
        self.ep_rewards=[]; self.ep_correct=[]; self.ep_types=[]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image_dir",default="data/train_images")
    p.add_argument("--encoder_dir",default="models/encoders_v2")
    p.add_argument("--out_dir",default="models/ppo_v2_sharp")
    p.add_argument("--n_pieces",type=int,default=4)
    p.add_argument("--steps",type=int,default=500000)
    p.add_argument("--use_context",type=int,default=1)
    args = p.parse_args()
    device = "cpu"
    pe = PieceEncoder(256)
    enc_path = os.path.join(args.encoder_dir,"piece_encoder_best.pt")
    if os.path.exists(enc_path):
        pe.load_state_dict(torch.load(enc_path,map_location=device))
        print(f"Loaded encoder: {enc_path}")
    pe.eval()
    for param in pe.parameters(): param.requires_grad = False
    cm = ContextModel(pe,256); cm.eval()
    tag = "ctx" if args.use_context else "noctx"
    out_dir = os.path.join(args.out_dir,f"{args.n_pieces}p_{tag}")
    os.makedirs(out_dir,exist_ok=True)
    def make_env():
        e = PuzzleEnvV2(args.image_dir,cm,n_pieces=args.n_pieces,
                        device=device,use_context=bool(args.use_context))
        return ActionMasker(e, lambda ev: ev.get_action_masks())
    env = DummyVecEnv([make_env for _ in range(4)])
    env = VecNormalize(env,norm_obs=True,norm_reward=True,clip_obs=10.0)
    ev_env = DummyVecEnv([make_env])
    ev_env = VecNormalize(ev_env,norm_obs=True,norm_reward=False,training=False)
    policy_kwargs = dict(
        features_extractor_class=PuzzleExtractorV2,
        features_extractor_kwargs=dict(features_dim=512,n_pieces=args.n_pieces),
        net_arch=dict(pi=[256,128],vf=[256,128]),
    )
    model = MaskablePPO("MlpPolicy",env,policy_kwargs=policy_kwargs,
        tensorboard_log=os.path.join(out_dir,"tb"),**PPO_KWARGS)
    callbacks = [
        CheckpointCallback(50000,out_dir,f"ppo_{args.n_pieces}p"),
        MaskableEvalCallback(ev_env,best_model_save_path=out_dir,
            eval_freq=25000,n_eval_episodes=10,verbose=1),
        MetricsCallback(args.n_pieces),
    ]
    print(f"\nTraining: {args.n_pieces} pieces | {args.steps:,} steps | context={args.use_context}")
    print(f"Output: {out_dir}\n")
    model.learn(args.steps,callback=callbacks,progress_bar=True)
    model.save(os.path.join(out_dir,f"ppo_{args.n_pieces}p_final.zip"))
    env.save(os.path.join(out_dir,f"vecnorm_{args.n_pieces}p.pkl"))
    print("Done.")

if __name__=="__main__":
    main()
