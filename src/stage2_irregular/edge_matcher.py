cd ~/puzzle_rl/src/stage6_context_graph_rl



python3 - <<'PY'

import sys, numpy as np

from pathlib import Path

sys.path.insert(0, ".")

from puzzle_env_combined_flat_reward import CutPuzzleEnv



test_dir = Path("data/ppo_puzzles/test")

puzzle_dirs = sorted(p for p in test_dir.iterdir()

                     if p.is_dir() and (p/"metadata.json").exists())



print("=" * 60)

print("ORACLE ENVIRONMENT TEST")

print("Oracle selects ONLY true edges, never false ones")

print("=" * 60)



total_solved = 0

total_correct = 0

total_wrong = 0

failures = []



for pd in puzzle_dirs:

    env = CutPuzzleEnv(

        puzzle_dir=str(pd),

        visual_model_path="models/visual_context_clean_split.pt",

        combined_model_path="models/combined_resnet_no_bbox_strict_clean.pt",

    )

    obs = env.reset()

    done = False

    steps = 0

info = {

    "correct_edges": 0,

    "wrong_edges": 0,

    "solved": False,

}

    while not done:

        mask = env.action_masks()

        valid = np.where(mask)[0]

        if len(valid) == 0:

            break



        # Oracle: find a valid action that is a true edge

        oracle_action = None

        for a in valid:

            c = env.current_candidates[a]

            if env.generator.is_true_pair(c.piece_a, c.piece_b):

                oracle_action = a

                break



        if oracle_action is None:

            # No valid true edge available — all remaining are false

            break



        obs, reward, terminated, truncated, info = env.step(oracle_action)

        done = terminated or truncated

        steps += 1



    correct = info.get("correct_edges", 0)

    wrong = info.get("wrong_edges", 0)

    solved = info.get("solved", False)

    total_solved += int(solved)

    total_correct += correct

    total_wrong += wrong



    mark = "✓" if solved else "✗"

    status = "SOLVED" if solved else "FAILED"

    print(f"  {pd.name}: {mark} {status}  correct={correct} wrong={wrong} steps={steps}")

    if not solved:

        failures.append(pd.name)



n = len(puzzle_dirs)

print(f"\nResults:")

print(f"  Solved: {total_solved}/{n} ({total_solved/n:.0%})")

print(f"  Avg correct: {total_correct/n:.1f}")

print(f"  Avg wrong: {total_wrong/n:.1f}")



if failures:

    print(f"\n  FAILED puzzles: {failures}")

    print(f"  This indicates an environment bug — oracle should solve everything.")

else:

    print(f"\n  All puzzles solved by oracle.")

    print(f"  Environment is valid. Perception is the confirmed bottleneck.")

PY