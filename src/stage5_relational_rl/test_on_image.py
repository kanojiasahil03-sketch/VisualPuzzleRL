"""
Test Stage 5 Relational RL on a Real Image.

Takes an image, cuts it into grid pieces, computes edge embeddings
from actual pixel data, and runs the trained agent to reassemble.

Usage:
    python test_on_image.py --image photo.jpg --model logs_stage5/3x3_run1/final_model --grid 3
    python test_on_image.py --image photo.jpg --model logs_stage5/2x2_run1/final_model --grid 2
"""

import argparse
import os
import sys
import numpy as np
from PIL import Image

from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

from env.relational_puzzle_env import RelationalPuzzleEnv
from env.puzzle_generator import (
    PuzzleData, TOP, RIGHT, BOTTOM, LEFT, OPPOSITE, SIDE_NAMES, SIDE_DELTA,
)


def cut_image_into_pieces(image_path: str, grid_rows: int, grid_cols: int):
    """
    Cut an image into grid_rows × grid_cols pieces.
    Returns list of piece images as numpy arrays and piece size.
    """
    img = Image.open(image_path).convert("RGB")
    W, H = img.size

    # Crop to exact multiple of grid
    piece_h = H // grid_rows
    piece_w = W // grid_cols
    img = img.crop((0, 0, piece_w * grid_cols, piece_h * grid_rows))

    pieces = []
    for r in range(grid_rows):
        for c in range(grid_cols):
            box = (c * piece_w, r * piece_h, (c + 1) * piece_w, (r + 1) * piece_h)
            piece = np.array(img.crop(box), dtype=np.float32) / 255.0
            pieces.append(piece)

    return pieces, (piece_h, piece_w), np.array(img)


def compute_edge_strip(piece: np.ndarray, side: int, strip_width: int = 8):
    """
    Extract a strip of pixels along one edge of a piece.
    Returns flattened pixel values as a 1D array.
    """
    h, w, c = piece.shape
    sw = min(strip_width, min(h, w) // 2)

    if side == TOP:
        strip = piece[:sw, :, :]
    elif side == BOTTOM:
        strip = piece[-sw:, :, :]
    elif side == LEFT:
        strip = piece[:, :sw, :]
    elif side == RIGHT:
        strip = piece[:, -sw:, :]

    return strip


def compute_edge_embedding(strip: np.ndarray, embed_dim: int = 16) -> np.ndarray:
    """
    Compute a fixed-size embedding from an edge strip.
    Uses downsampled RGB values along the edge for discrimination.
    """
    # Average across strip thickness → 1D profile along edge
    if strip.shape[0] <= strip.shape[1]:
        profile = strip.mean(axis=0)  # (W, 3)
    else:
        profile = strip.mean(axis=1)  # (H, 3)

    n_pixels = profile.shape[0]
    n_segments = embed_dim // 3  # use all 3 channels

    # Downsample to n_segments spatial points
    indices = np.linspace(0, n_pixels - 1, n_segments, dtype=int)
    sampled = profile[indices]  # (n_segments, 3)

    # Flatten: [R0, G0, B0, R1, G1, B1, ...]
    embedding = sampled.flatten()[:embed_dim].astype(np.float32)

    # Pad if needed
    if len(embedding) < embed_dim:
        embedding = np.pad(embedding, (0, embed_dim - len(embedding)))

    # Normalise to unit vector
    norm = np.linalg.norm(embedding)
    if norm > 1e-8:
        embedding /= norm

    return embedding


def compute_piece_embedding(piece: np.ndarray, embed_dim: int = 32) -> np.ndarray:
    """
    Compute a global piece embedding from its image.
    Uses spatial color histograms.
    """
    h, w, c = piece.shape

    # Divide piece into a grid and compute color stats
    grid = 4  # 4x4 spatial grid
    embedding = []
    for gr in range(grid):
        for gc in range(grid):
            r0, r1 = gr * h // grid, (gr + 1) * h // grid
            c0, c1 = gc * w // grid, (gc + 1) * w // grid
            region = piece[r0:r1, c0:c1, :]
            embedding.extend([region[:, :, ch].mean() for ch in range(3)])

    embedding = np.array(embedding[:embed_dim], dtype=np.float32)

    # Pad if needed
    if len(embedding) < embed_dim:
        embedding = np.pad(embedding, (0, embed_dim - len(embedding)))

    # Normalise
    norm = np.linalg.norm(embedding)
    if norm > 1e-8:
        embedding /= norm

    return embedding


def build_puzzle_data_from_image(
    image_path: str, grid_rows: int, grid_cols: int,
    piece_embed_dim: int = 32, edge_embed_dim: int = 16,
) -> tuple:
    """
    Build PuzzleData from a real image.
    Returns (puzzle_data, pieces, original_image).
    """
    pieces, piece_size, orig_img = cut_image_into_pieces(image_path, grid_rows, grid_cols)
    N = grid_rows * grid_cols

    # Compute piece embeddings
    piece_emb = np.zeros((N, piece_embed_dim), dtype=np.float32)
    for i, piece in enumerate(pieces):
        piece_emb[i] = compute_piece_embedding(piece, piece_embed_dim)

    # Compute edge embeddings
    edge_emb = np.zeros((N, 4, edge_embed_dim), dtype=np.float32)
    for i, piece in enumerate(pieces):
        for side in range(4):
            strip = compute_edge_strip(piece, side)
            edge_emb[i, side] = compute_edge_embedding(strip, edge_embed_dim)

    # True positions
    true_pos = np.zeros((N, 2), dtype=np.int32)
    for idx in range(N):
        true_pos[idx] = divmod(idx, grid_cols)

    # True adjacency
    true_adj = np.zeros((N, N, 4), dtype=np.float32)
    edge_pairs = []
    for r in range(grid_rows):
        for c in range(grid_cols):
            idx = r * grid_cols + c
            for side, (dr, dc) in SIDE_DELTA.items():
                nr, nc = r + dr, c + dc
                if 0 <= nr < grid_rows and 0 <= nc < grid_cols:
                    n_idx = nr * grid_cols + nc
                    true_adj[idx, n_idx, side] = 1.0
                    opp = OPPOSITE[side]
                    edge_pairs.append((idx, side, n_idx, opp))

    data = PuzzleData(
        grid_rows=grid_rows,
        grid_cols=grid_cols,
        num_pieces=N,
        piece_embeddings=piece_emb,
        edge_embeddings=edge_emb,
        true_positions=true_pos,
        true_adjacency=true_adj,
        edge_pairs=edge_pairs,
    )

    # Check edge similarity quality
    match_sims = []
    non_match_sims = []
    visited = set()
    for (i, si, j, sj) in edge_pairs:
        key = (min(i, j), max(i, j))
        if key in visited:
            continue
        visited.add(key)
        sim = float(np.dot(edge_emb[i, si], edge_emb[j, sj]))
        match_sims.append(sim)

    for _ in range(50):
        i, j = np.random.randint(N), np.random.randint(N)
        si, sj = np.random.randint(4), np.random.randint(4)
        if i != j and true_adj[i, j, si] == 0:
            sim = float(np.dot(edge_emb[i, si], edge_emb[j, sj]))
            non_match_sims.append(sim)

    print(f"\nEdge similarity from REAL image:")
    if match_sims:
        print(f"  Matching:     mean={np.mean(match_sims):.3f}  "
              f"min={np.min(match_sims):.3f}  max={np.max(match_sims):.3f}")
    if non_match_sims:
        print(f"  Non-matching: mean={np.mean(non_match_sims):.3f}  "
              f"min={np.min(non_match_sims):.3f}  max={np.max(non_match_sims):.3f}")

    return data, pieces, orig_img


def save_result_image(pieces, grid_rows, grid_cols, assembly_order, piece_size, save_path):
    """
    Save a visualisation showing the agent's assembly.
    Left: original. Right: agent's reconstruction.
    """
    ph, pw = piece_size
    h, w = grid_rows * ph, grid_cols * pw

    # Reconstruct based on assembly
    canvas = np.ones((h, w, 3), dtype=np.float32)
    for piece_idx, (ar, ac) in assembly_order.items():
        piece = pieces[piece_idx]
        r0, r1 = ar * ph, (ar + 1) * ph
        c0, c1 = ac * pw, (ac + 1) * pw
        # Handle size mismatch
        actual_h = min(piece.shape[0], r1 - r0)
        actual_w = min(piece.shape[1], c1 - c0)
        canvas[r0:r0 + actual_h, c0:c0 + actual_w, :] = piece[:actual_h, :actual_w, :]

    result = Image.fromarray((canvas * 255).astype(np.uint8))
    result.save(save_path)
    print(f"Result saved to {save_path}")


def mask_fn(env):
    return env.action_masks()


def main():
    parser = argparse.ArgumentParser(description="Test Stage 5 on real image")
    parser.add_argument("--image", type=str, required=True, help="Path to image")
    parser.add_argument("--model", type=str, required=True, help="Path to trained model")
    parser.add_argument("--grid", type=int, default=3, help="Grid size")
    parser.add_argument("--grid_rows", type=int, default=None)
    parser.add_argument("--grid_cols", type=int, default=None)
    parser.add_argument("--save", type=str, default="result.png", help="Output image path")
    args = parser.parse_args()

    rows = args.grid_rows or args.grid
    cols = args.grid_cols or args.grid

    print(f"Image: {args.image}")
    print(f"Grid:  {rows}×{cols} = {rows * cols} pieces")
    print(f"Model: {args.model}")

    # Build puzzle from image
    data, pieces, orig_img = build_puzzle_data_from_image(
        args.image, rows, cols
    )

    # Create env and inject real puzzle data
    env = RelationalPuzzleEnv(
        grid_rows=rows, grid_cols=cols,
        new_puzzle_each_reset=False,  # don't generate new puzzles
    )
    env.puzzle_data = data
    env = ActionMasker(env, mask_fn)

    # Load model
    model = MaskablePPO.load(args.model)

    # Run agent
    obs, info = env.reset()
    # Re-inject data after reset (reset may overwrite)
    env_inner = env
    while hasattr(env_inner, 'env'):
        env_inner = env_inner.env
    env_inner.puzzle_data = data

    obs = env_inner._get_obs()
    done = False
    assembly_order = {0: (0, 0)}  # piece 0 auto-placed

    print(f"\n{'='*50}")
    print("Agent assembly sequence:")
    print(f"{'='*50}")
    print(f"  [auto] piece 0 → (0,0)")

    step = 0
    while not done:
        mask = env.action_masks()
        action, _ = model.predict(obs, deterministic=True, action_masks=mask)
        obs, reward, term, trunc, info = env.step(action)
        done = term or trunc
        step += 1

        if info.get('valid'):
            a = info['action']
            mark = '✓' if info.get('is_correct') else '✗'
            print(f"  [{step}] piece {a['piece']} → anchor {a['anchor']} "
                  f"{a['side']} rot={a['rotation']}° {mark}  "
                  f"(reward={reward:.2f})")

            # Track assembly position
            piece_idx = int(a['piece'])
            anchor_idx = int(a['anchor'])
            side_name = a['side']
            side_map = {'top': TOP, 'right': RIGHT, 'bottom': BOTTOM, 'left': LEFT}
            side = side_map[side_name]
            ar, ac = int(env_inner.assembly_pos[anchor_idx][0]), int(env_inner.assembly_pos[anchor_idx][1])
            dr, dc = SIDE_DELTA[side]
            assembly_order[piece_idx] = (ar + dr, ac + dc)

    env_inner.render()

    # Save result
    piece_size = (pieces[0].shape[0], pieces[0].shape[1])
    save_result_image(pieces, rows, cols, assembly_order, piece_size, args.save)

    # Summary
    acc = info.get('final_accuracy', 0)
    print(f"\nFinal accuracy: {acc:.0%}")
    if acc == 1.0:
        print("PERFECT SOLVE on real image!")
    else:
        print(f"Placed {info.get('num_correct', '?')}/{rows * cols} correctly")


if __name__ == "__main__":
    main()
