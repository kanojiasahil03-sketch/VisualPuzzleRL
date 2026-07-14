import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sb3_contrib import MaskablePPO

from env.irregular_gym_env import IrregularPuzzleGymEnv


MODEL_PATH = ROOT / "results" / "maskable_ppo_irregular_synthetic.zip"


def evaluate_one_episode(seed=123):
    env = IrregularPuzzleGymEnv(
        num_pieces=8,
        top_k=10,
        max_steps=20,
        seed=seed
    )

    model = MaskablePPO.load(str(MODEL_PATH))

    obs, info = env.reset()

    done = False
    total_reward = 0.0
    step = 0
    correct = 0
    wrong = 0

    print("Evaluating trained Maskable PPO")
    print("Initial action mask:", env.action_masks())

    while not done:
        action_masks = env.action_masks()

        action, _ = model.predict(
            obs,
            deterministic=True,
            action_masks=action_masks
        )

        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_reward += reward
        step += 1

        if info.get("is_true", False):
            correct += 1
        else:
            wrong += 1

        print(
            f"Step {step}: action={int(action)}, "
            f"candidate={info.get('candidate_id')}, "
            f"{info.get('piece_a')}-{info.get('piece_b')}, "
            f"true={info.get('is_true')}, "
            f"valid={info.get('valid')}, "
            f"score={info.get('score'):.3f}, "
            f"reward={reward:.3f}, "
            f"done={done}"
        )

    print("\nFinal results")
    print("Total reward:", total_reward)
    print("Correct actions:", correct)
    print("Wrong actions:", wrong)

    env.render()


if __name__ == "__main__":
    evaluate_one_episode(seed=123)