import sys, os
import numpy as np
import cv2 as cv
sys.path.insert(0, os.path.dirname(__file__))
from puzzle_generator import PuzzleGenerator
from edge_extractor import EdgeExtractor
from compatibility import build_compatibility_matrix
from puzzle_env import PuzzleEnv
from visualise_result import visualise_solution
from stable_baselines3 import PPO

IMAGES = {
    'portrait': '/home/sahil/puzzle_rl/data/test_images/IMG_0130.JPG',
    'space':    '/home/sahil/puzzle_rl/data/test_images/IMG_0099.JPG',
    'batman':   '/home/sahil/puzzle_rl/data/test_images/IMG_0097.JPG',
}

GRIDS = [3, 4, 5, 6]
OUT_DIR = '/home/sahil/puzzle_rl/results/stage1_demo'
os.makedirs(OUT_DIR, exist_ok=True)

for img_name, img_path in IMAGES.items():
    if not os.path.exists(img_path):
        print(f"Skipping {img_name}: not found at {img_path}")
        continue
    for gs in GRIDS:
        print(f"\n=== {img_name} {gs}x{gs} ===")
        img = cv.imread(img_path)
        img = cv.resize(img, (800, 800))
        tmp = f'/tmp/stage1_{img_name}_{gs}.jpg'
        cv.imwrite(tmp, img)

        gen = PuzzleGenerator(tmp, grid_rows=gs, grid_cols=gs,
                              amplitude=40, seed=42)
        pieces = gen.generate()
        descriptors = EdgeExtractor(pieces, gen.image).extract_all()
        matrix = build_compatibility_matrix(descriptors)
        correct_pos = {p['idx']: p['correct_position'] for p in pieces}
        env = PuzzleEnv(descriptors, matrix, correct_pos)

        model_path = f'/home/sahil/puzzle_rl/models/ppo_{gs}x{gs}.zip'
        if not os.path.exists(model_path):
            print(f"  Model not found: {model_path}")
            continue
        model = PPO.load(model_path)

        out_dir = f'{OUT_DIR}/{img_name}_{gs}x{gs}'
        visualise_solution(gen, pieces, env, model, output_dir=out_dir)

print("\nAll done. Results in:", OUT_DIR)
