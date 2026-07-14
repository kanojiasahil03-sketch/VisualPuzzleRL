import sys, os, torch, numpy as np, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from encoders.piece_encoder import PieceEncoder
from context.set_transformer import ContextModel
from environment.puzzle_graph_env import PuzzleGraphEnv, GRID_SIZE, N_ROT_BINS
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

def circular_rot_error(pred, true, n_bins=N_ROT_BINS):
    diff = abs(pred - true) % n_bins
    return min(diff, n_bins - diff)

def get_action_random(env, masks):
    vp = np.where(masks[:env.n_pieces])[0]
    vl = np.where(masks[env.n_pieces:])[0]
    if len(vp)==0 or len(vl)==0: return None
    return [int(np.random.choice(vp)), int(np.random.choice(vl))]

def get_action_oracle_colour(env, masks):
    vp = np.where(masks[:env.n_pieces])[0]
    vl = np.where(masks[env.n_pieces:])[0]
    if len(vp)==0 or len(vl)==0: return None
    best_score, best_action = -1, [int(vp[0]), int(vl[0])]
    for pi in vp:
        pm = env.pieces[pi]["image"].astype(np.float32).mean(axis=(0,1))/255.0
        for pl in vl[::max(1,len(vl)//16)]:
            cell_idx = pl // N_ROT_BINS
            gx = cell_idx % GRID_SIZE
            gy = cell_idx // GRID_SIZE
            H, W = env.reference.shape[:2]
            cw, ch = W//GRID_SIZE, H//GRID_SIZE
            patch = env.reference[gy*ch:min((gy+1)*ch,H), gx*cw:min((gx+1)*cw,W)]
            if patch.size == 0: continue
            rm = patch.astype(np.float32).mean(axis=(0,1))/255.0
            score = float(np.exp(-np.mean((pm-rm)**2)*5.0))
            if score > best_score:
                best_score, best_action = score, [int(pi), int(pl)]
    return best_action

def run_episode(env, policy, ppo_model=None, ppo_vec=None):
    obs, _ = env.reset()
    masks  = env.get_action_masks()
    step_results, ep_adj, ep_col, final_sim = [], [], [], 0.0
    for step in range(env.n_pieces * 2):
        if policy == "random":
            action = get_action_random(env, masks)
        elif policy == "oracle_colour":
            action = get_action_oracle_colour(env, masks)
        elif policy == "ppo":
            obs_norm = ppo_vec.normalize_obs(obs[None])[0]
            act, _ = ppo_model.predict(obs_norm, deterministic=True, action_masks=masks)
            action = [int(act[0]), int(act[1])]
        if action is None: break
        obs, reward, term, trunc, info = env.step(action)
        masks = env.get_action_masks()
        pred_gx  = info.get("pred_gx", -1)
        pred_gy  = info.get("pred_gy", -1)
        pred_rot = info.get("pred_rot",  0)
        true_gx  = info.get("true_gx", -1)
        true_gy  = info.get("true_gy", -1)
        true_rot = info.get("true_rot",  0)
        if true_gx >= 0:
            cell_err = abs(pred_gx-true_gx) + abs(pred_gy-true_gy)
            rot_err  = circular_rot_error(pred_rot, true_rot)
            correct  = (pred_gx==true_gx and pred_gy==true_gy)
            step_results.append({"step":step,"correct":correct,"cell_err":cell_err,"rot_err":rot_err})
        if "adj_reward"    in info: ep_adj.append(info["adj_reward"])
        if "colour_reward" in info: ep_col.append(info["colour_reward"])
        if "final_pixel_similarity" in info: final_sim = info["final_pixel_similarity"]
        if term or trunc: break
    n_correct = sum(r["correct"] for r in step_results)
    n_total   = len(step_results)
    return {
        "piece_accuracy":  n_correct/max(n_total,1),
        "mean_cell_error": np.mean([r["cell_err"] for r in step_results]) if step_results else 0,
        "mean_rot_error":  np.mean([r["rot_err"]  for r in step_results]) if step_results else 0,
        "final_sim":       final_sim,
        "adj":             np.mean(ep_adj) if ep_adj else 0,
        "colour":          np.mean(ep_col) if ep_col else 0,
        "step_results":    step_results,
    }

def evaluate(model_dir, encoder_dir, image_dir, n_pieces=4, n_episodes=30):
    pe = PieceEncoder(256)
    pe.load_state_dict(torch.load(os.path.join(encoder_dir,"piece_encoder_best.pt"), map_location="cpu"))
    pe.eval()
    for p in pe.parameters(): p.requires_grad = False
    cm = ContextModel(pe, 256)
    cm.eval()
    def make_env():
        e = PuzzleGraphEnv(image_dir, cm, n_pieces=n_pieces)
        return ActionMasker(e, lambda ev: ev.get_action_masks())
    ppo_vec = DummyVecEnv([make_env])
    vecnorm_file = os.path.join(model_dir, f"vecnorm_{n_pieces}p.pkl")
    if not os.path.exists(vecnorm_file):
        vecnorm_file = os.path.join(model_dir, "vecnorm_4p.pkl")
    ppo_vec = VecNormalize.load(vecnorm_file, ppo_vec)
    ppo_vec.training = False
    model_file = os.path.join(model_dir, f"ppo_{n_pieces}p_final.zip")
    if not os.path.exists(model_file):
        model_file = os.path.join(model_dir, "ppo_4p_final.zip")
    ppo_model = MaskablePPO.load(model_file, env=ppo_vec)
    print("PPO loaded")
    test_env = PuzzleGraphEnv(image_dir, cm, n_pieces=n_pieces)
    agents = {"Random":"random","Oracle colour":"oracle_colour","PPO":"ppo"}
    all_results = {}
    print(f"Evaluating {n_episodes} episodes per agent...")
    for name, policy in agents.items():
        print(f"  {name}...")
        eps = [run_episode(test_env, policy,
                           ppo_model if policy=="ppo" else None,
                           ppo_vec   if policy=="ppo" else None)
               for _ in range(n_episodes)]
        all_results[name] = eps
        print(f"    accuracy={np.mean([e['piece_accuracy'] for e in eps]):.3f}")
    print("\n" + "="*65)
    print(f"  n_pieces={n_pieces} | n_episodes={n_episodes}")
    print("="*65)
    print(f"{'Metric':<26} {'Random':>10} {'Oracle':>10} {'PPO':>10}")
    print("-"*65)
    for label, key in [
        ("Piece accuracy","piece_accuracy"),
        ("Mean cell error","mean_cell_error"),
        ("Mean rotation error","mean_rot_error"),
        ("Final similarity","final_sim"),
        ("Adjacency reward","adj"),
        ("Colour reward","colour"),
    ]:
        vals = {n: np.mean([e[key] for e in eps]) for n,eps in all_results.items()}
        print(f"{label:<26} {vals['Random']:>10.3f} {vals['Oracle colour']:>10.3f} {vals['PPO']:>10.3f}")
    print("="*65)
    print("\nPer-step accuracy:")
    print(f"{'Step':<8} {'Random':>10} {'Oracle':>10} {'PPO':>10}")
    print("-"*40)
    for step in range(n_pieces):
        row = {}
        for name, eps in all_results.items():
            accs = [float(ep["step_results"][step]["correct"])
                    for ep in eps if step < len(ep["step_results"])]
            row[name] = np.mean(accs) if accs else 0.0
        print(f"{step+1:<8} {row['Random']:>10.3f} {row['Oracle colour']:>10.3f} {row['PPO']:>10.3f}")
    ppo_acc = np.mean([e["piece_accuracy"] for e in all_results["PPO"]])
    rnd_acc = np.mean([e["piece_accuracy"] for e in all_results["Random"]])
    print(f"\nPPO vs Random: {ppo_acc-rnd_acc:+.3f}")
    if ppo_acc > rnd_acc + 0.05:
        print("Result: PPO is genuinely learning")
    else:
        print("Result: PPO not significantly better")
    return all_results

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir",  default="models/ppo_exp2_clip015/stage_0_4p")
    p.add_argument("--encoder_dir",default="models/encoders")
    p.add_argument("--image_dir",  default="data/train_images")
    p.add_argument("--n_pieces",   type=int, default=4)
    p.add_argument("--n_episodes", type=int, default=30)
    args = p.parse_args()
    evaluate(args.model_dir, args.encoder_dir, args.image_dir, args.n_pieces, args.n_episodes)
