import sys
import os
import numpy as np
import cv2 as cv
sys.path.insert(0, os.path.dirname(__file__))

from puzzle_generator import PuzzleGenerator
from edge_extractor import EdgeExtractor
from compatibility import build_compatibility_matrix
from puzzle_env import PuzzleEnv
from stable_baselines3 import PPO


def visualise_solution(gen, pieces, env, model, output_dir='/tmp/puzzle_result'):
    os.makedirs(output_dir, exist_ok=True)

    # Run PPO
    obs, _ = env.reset(seed=42)
    done   = False
    log    = []

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        current_piece = env.piece_order[env.current_piece_idx]
        obs, reward, terminated, truncated, info = env.step(int(action))
        correct = env.correct_pos[current_piece] == int(action)
        log.append((current_piece, int(action), correct))
        done = terminated or truncated

    correct_count = sum(1 for _, _, c in log if c)
    print(f"\nPPO Result: {correct_count}/{len(log)} correct")
    print("\nPlacement log:")
    for piece, pos, correct in log:
        print(f"  Piece {piece} → Position {pos} {'✅' if correct else '❌'}")

    # ── Image 1: Scattered pieces ─────────────────────────────
    scattered = gen._make_scattered()
    cv.imwrite(f'{output_dir}/1_scattered.png', scattered)

    # ── Image 2: Cuts visualised ──────────────────────────────
    cuts = gen._visualise_cuts()
    cv.imwrite(f'{output_dir}/2_cuts.png', cuts)

    # ── Image 3: PPO solved result ────────────────────────────
    g          = gen.grid_rows
    cell_h     = gen.H // g
    cell_w     = gen.W // g
    # Render solved image using actual piece contours
    result_img = np.ones((gen.H, gen.W, 3), dtype=np.uint8) * 255

    for position in range(env.n_pieces):
        piece_idx = env.board[position]
        if piece_idx < 0:
            continue

        piece = pieces[piece_idx]
        row   = position // g
        col   = position % g

        bx, by, bw, bh = piece['bbox']

        # Target position in solved grid
        dst_x = col * (gen.W // g)
        dst_y = row * (gen.H // g)

        piece_img = piece['image']
        mask      = piece['mask']
        ph, pw    = piece_img.shape[:2]

        # Clip bounds
        x1 = max(0, dst_x); y1 = max(0, dst_y)
        x2 = min(gen.W, dst_x + pw)
        y2 = min(gen.H, dst_y + ph)
        px1 = x1 - dst_x; py1 = y1 - dst_y
        px2 = px1 + (x2 - x1)
        py2 = py1 + (y2 - y1)

        if x2 <= x1 or y2 <= y1:
            continue

        roi    = result_img[y1:y2, x1:x2]
        p_crop = piece_img[py1:py2, px1:px2]
        m_crop = mask[py1:py2, px1:px2]

        # Use actual piece contour mask
        m3  = cv.cvtColor(m_crop, cv.COLOR_GRAY2BGR)
        fg  = cv.bitwise_and(p_crop, m3)
        bg  = cv.bitwise_and(roi, cv.bitwise_not(m3))
        result_img[y1:y2, x1:x2] = cv.add(fg, bg)

        # Draw thin cut lines between pieces
        color = (0, 200, 0) if env.board[position] == env.correct_pos.get(
            piece_idx, -1) else (0, 0, 255)
        cv.putText(result_img, f'P{piece_idx}',
                   (min(dst_x + pw//2 - 15, gen.W-50),
                    min(dst_y + ph//2 + 8, gen.H-10)),
                   cv.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        
    cv.imwrite(f'{output_dir}/3_ppo_solved.png', result_img)

    # ── Image 4: Ground truth ─────────────────────────────────
    cv.imwrite(f'{output_dir}/4_ground_truth.png', gen.image)

    # ── Image 5: Side by side comparison ─────────────────────
    h = 400
    def resize(img):
        ratio = h / img.shape[0]
        w     = int(img.shape[1] * ratio)
        return cv.resize(img, (w, h))

    sc_r  = resize(scattered)[:, :500]
    res_r = resize(result_img)[:, :500]
    gt_r  = resize(gen.image)[:, :500]

    def label(img, text):
        out = img.copy()
        cv.rectangle(out, (0, 0), (out.shape[1], 40), (30, 30, 30), -1)
        cv.putText(out, text, (10, 28),
                   cv.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        return out

    sc_r  = label(sc_r,  '1. Scattered (input)')
    res_r = label(res_r, f'2. PPO Solved ({correct_count}/{env.n_pieces} correct)')
    gt_r  = label(gt_r,  '3. Ground Truth')

    comparison = np.hstack([sc_r, res_r, gt_r])
    cv.imwrite(f'{output_dir}/5_comparison.png', comparison)

    print(f"\nImages saved to {output_dir}/")
    print("  1_scattered.png     - input")
    print("  2_cuts.png          - cut lines visualised")
    print("  3_ppo_solved.png    - PPO solution")
    print("  4_ground_truth.png  - original image")
    print("  5_comparison.png    - side by side")


if __name__ == '__main__':
    # Generate puzzle
    test_img = np.zeros((600, 800, 3), dtype=np.uint8)
    test_img[0:200,   0:267]  = [255, 100, 100]
    test_img[0:200,   267:533]= [100, 255, 100]
    test_img[0:200,   533:800]= [100, 100, 255]
    test_img[200:400, 0:267]  = [255, 255, 100]
    test_img[200:400, 267:533]= [255, 100, 255]
    test_img[200:400, 533:800]= [100, 255, 255]
    test_img[400:600, 0:267]  = [200, 150, 100]
    test_img[400:600, 267:533]= [150, 200, 100]
    test_img[400:600, 533:800]= [100, 150, 200]
    noise = np.random.randint(0, 30, test_img.shape, dtype=np.uint8)
    test_img = cv.add(test_img, noise)
    cv.imwrite('/tmp/test_image.png', test_img)

    gen = PuzzleGenerator('/tmp/test_image.png', grid_rows=3, grid_cols=3,
                          amplitude=50, seed=42)
    pieces = gen.generate()

    from edge_extractor import EdgeExtractor
    extractor   = EdgeExtractor(pieces, gen.image)
    descriptors = extractor.extract_all()
    matrix      = build_compatibility_matrix(descriptors)
    correct_pos = {p['idx']: p['correct_position'] for p in pieces}

    env   = PuzzleEnv(descriptors, matrix, correct_pos)
    model = PPO.load('/home/sahil/puzzle_rl/models/best_model.zip')

    visualise_solution(gen, pieces, env, model)