"""evaluate_v2.py - Evaluation for new pipeline."""
import sys, os, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from encoders.piece_encoder import PieceEncoder
from context.set_transformer import ContextModel
from environment.puzzle_env_v2 import PuzzleEnvV2, GRID_SIZE, N_ROT_BINS
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

def circular_rot_error(pred,true,n=N_ROT_BINS):
    d = abs(pred-true)%n
    return min(d,n-d)

def run_episode(env, policy, ppo_model=None, ppo_vec=None):
    obs,_ = env.reset()
    masks = env.get_action_masks()
    results = []; final_sim = 0.0
    for step in range(env.n_pieces*2):
        vp = np.where(masks[:env.n_pieces])[0]
        vl = np.where(masks[env.n_pieces:])[0]
        if len(vp)==0 or len(vl)==0: break
        if policy=="random":
            action = [int(np.random.choice(vp)),int(np.random.choice(vl))]
        elif policy=="ppo":
            obs_n = ppo_vec.normalize_obs(obs[None])[0]
            act,_ = ppo_model.predict(obs_n,deterministic=True,action_masks=masks)
            action = [int(act[0]),int(act[1])]
        obs,reward,term,trunc,info = env.step(action)
        masks = env.get_action_masks()
        if info.get("true_gx",-1)>=0:
            results.append({
                "correct":info["pred_gx"]==info["true_gx"] and info["pred_gy"]==info["true_gy"],
                "cell_err":abs(info["pred_gx"]-info["true_gx"])+abs(info["pred_gy"]-info["true_gy"]),
                "rot_err":circular_rot_error(info["pred_rot"],info["true_rot"]),
                "type":info.get("piece_type","interior"),
                "reward":info.get("step_reward",0),
            })
        if "final_reward" in info: final_sim = info["final_reward"]
        if term or trunc: break
    nc = sum(r["correct"] for r in results)
    nt = len(results)
    return {
        "accuracy":nc/max(nt,1),
        "cell_error":np.mean([r["cell_err"] for r in results]) if results else 0,
        "rot_error":np.mean([r["rot_err"] for r in results]) if results else 0,
        "final_reward":final_sim,
        "mean_step_reward":np.mean([r["reward"] for r in results]) if results else 0,
        "step_results":results,
    }

def evaluate(model_dir,encoder_dir,image_dir,n_pieces=4,n_episodes=30):
    pe = PieceEncoder(256)
    pe.load_state_dict(torch.load(os.path.join(encoder_dir,"piece_encoder_best.pt"),map_location="cpu"))
    pe.eval()
    for p in pe.parameters(): p.requires_grad=False
    cm = ContextModel(pe,256); cm.eval()
    def make_env():
        e = PuzzleEnvV2(image_dir,cm,n_pieces=n_pieces)
        return ActionMasker(e,lambda ev:ev.get_action_masks())
    vn = os.path.join(model_dir,f"vecnorm_{n_pieces}p.pkl")
    mf = os.path.join(model_dir,f"ppo_{n_pieces}p_final.zip")
    ppo_vec = DummyVecEnv([make_env])
    ppo_vec = VecNormalize.load(vn,ppo_vec); ppo_vec.training=False
    ppo_model = MaskablePPO.load(mf,env=ppo_vec)
    print("PPO loaded")
    test_env = PuzzleEnvV2(image_dir,cm,n_pieces=n_pieces)
    all_results = {}
    for name,pol in [("Random","random"),("PPO","ppo")]:
        print(f"  {name}...")
        eps = [run_episode(test_env,pol,ppo_model if pol=="ppo" else None,
                           ppo_vec if pol=="ppo" else None) for _ in range(n_episodes)]
        all_results[name] = eps
        print(f"    accuracy={np.mean([e['accuracy'] for e in eps]):.3f}")
    print("\n"+"="*55)
    print(f"{'Metric':<25} {'Random':>10} {'PPO':>10}")
    print("-"*55)
    for label,key in [("Piece accuracy","accuracy"),("Mean cell error","cell_error"),
        ("Mean rotation error","rot_error"),("Mean step reward","mean_step_reward"),
        ("Final reward","final_reward")]:
        vals = {n:np.mean([e[key] for e in eps]) for n,eps in all_results.items()}
        print(f"{label:<25} {vals['Random']:>10.3f} {vals['PPO']:>10.3f}")
    print("="*55)
    print("\nPer-step accuracy:")
    print(f"{'Step':<8} {'Random':>10} {'PPO':>10}")
    for step in range(n_pieces):
        row = {}
        for name,eps in all_results.items():
            accs = [float(ep["step_results"][step]["correct"]) for ep in eps if step<len(ep["step_results"])]
            row[name] = np.mean(accs) if accs else 0.0
        print(f"{step+1:<8} {row['Random']:>10.3f} {row['PPO']:>10.3f}")

if __name__=="__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir",required=True)
    p.add_argument("--encoder_dir",default="models/encoders_v2")
    p.add_argument("--image_dir",default="data/train_images")
    p.add_argument("--n_pieces",type=int,default=4)
    p.add_argument("--n_episodes",type=int,default=30)
    args = p.parse_args()
    evaluate(args.model_dir,args.encoder_dir,args.image_dir,args.n_pieces,args.n_episodes)
