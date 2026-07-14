"""
Synthetic Puzzle Generator for Stage 5 Relational RL.

Generates puzzle pieces with:
- Piece embeddings (global appearance)
- Edge embeddings (per-side features)
- Ground truth adjacency

Design principle: matching edges (true neighbours) have high cosine similarity,
non-matching edges have low similarity. This gives the RL agent learnable signal
through the observation space, while the reward uses ground truth correctness.

Usage:
    puzzle = SyntheticPuzzle(grid_rows=2, grid_cols=2, piece_embed_dim=32, edge_embed_dim=16)
    data = puzzle.generate()
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Tuple, Optional


@dataclass
class PuzzleData:
    """All data for one puzzle instance."""
    grid_rows: int
    grid_cols: int
    num_pieces: int
    piece_embeddings: np.ndarray    # (N, piece_embed_dim)
    edge_embeddings: np.ndarray     # (N, 4, edge_embed_dim)  sides: T=0, R=1, B=2, L=3
    true_positions: np.ndarray      # (N, 2)  each piece's (row, col) in the grid
    # Adjacency: true_adj[i, j, s] = 1 if piece j is piece i's neighbour on side s
    true_adjacency: np.ndarray      # (N, N, 4)
    # Edge pairs: list of (piece_i, side_i, piece_j, side_j) for all true adjacencies
    edge_pairs: list


# Side constants
TOP, RIGHT, BOTTOM, LEFT = 0, 1, 2, 3
OPPOSITE = {TOP: BOTTOM, BOTTOM: TOP, LEFT: RIGHT, RIGHT: LEFT}
SIDE_NAMES = {TOP: "top", RIGHT: "right", BOTTOM: "bottom", LEFT: "left"}
# Delta (row, col) when connecting on a given side of the anchor
SIDE_DELTA = {TOP: (-1, 0), RIGHT: (0, 1), BOTTOM: (1, 0), LEFT: (0, -1)}


class SyntheticPuzzle:
    """
    Generates synthetic puzzle data for training the relational RL agent.

    Edge embeddings are constructed so that true-neighbour edges have
    cosine similarity ~0.85 and non-neighbour edges have ~0.15.
    This simulates what a trained edge encoder would produce.
    """

    def __init__(
        self,
        grid_rows: int = 2,
        grid_cols: int = 2,
        piece_embed_dim: int = 32,
        edge_embed_dim: int = 16,
        match_similarity: float = 0.85,
        noise_std: float = 0.1,
        seed: Optional[int] = None,
    ):
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.num_pieces = grid_rows * grid_cols
        self.piece_embed_dim = piece_embed_dim
        self.edge_embed_dim = edge_embed_dim
        self.match_similarity = match_similarity
        self.noise_std = noise_std
        self.rng = np.random.RandomState(seed)

    def _pos_to_idx(self, row: int, col: int) -> int:
        """Convert grid position to piece index."""
        return row * self.grid_cols + col

    def _idx_to_pos(self, idx: int) -> Tuple[int, int]:
        """Convert piece index to grid position."""
        return divmod(idx, self.grid_cols)

    def generate(self) -> PuzzleData:
        """Generate one puzzle instance with embeddings and ground truth."""
        N = self.num_pieces
        d_p = self.piece_embed_dim
        d_e = self.edge_embed_dim

        # --- Piece embeddings: random unit vectors ---
        piece_emb = self.rng.randn(N, d_p).astype(np.float32)
        piece_emb /= np.linalg.norm(piece_emb, axis=1, keepdims=True) + 1e-8

        # --- True positions ---
        true_pos = np.zeros((N, 2), dtype=np.int32)
        for idx in range(N):
            true_pos[idx] = self._idx_to_pos(idx)

        # --- Build true adjacency ---
        true_adj = np.zeros((N, N, 4), dtype=np.float32)
        edge_pairs = []

        for r in range(self.grid_rows):
            for c in range(self.grid_cols):
                idx = self._pos_to_idx(r, c)
                # Check each side for a neighbour
                for side, (dr, dc) in SIDE_DELTA.items():
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < self.grid_rows and 0 <= nc < self.grid_cols:
                        n_idx = self._pos_to_idx(nr, nc)
                        true_adj[idx, n_idx, side] = 1.0
                        opp = OPPOSITE[side]
                        edge_pairs.append((idx, side, n_idx, opp))

        # --- Edge embeddings ---
        # Strategy: for each pair of true-adjacent edges, generate a shared
        # "edge signature" then add noise. Non-adjacent edges get independent random vectors.

        # First, generate independent random edge embeddings
        edge_emb = self.rng.randn(N, 4, d_e).astype(np.float32)

        # For each true adjacency pair, make the edges similar
        visited = set()
        for (i, si, j, sj) in edge_pairs:
            pair_key = (min(i, j), max(i, j))
            if pair_key in visited:
                continue
            visited.add(pair_key)

            # Create a shared signature
            signature = self.rng.randn(d_e).astype(np.float32)
            signature /= np.linalg.norm(signature) + 1e-8

            # Set matching edges to signature + small noise
            noise_i = self.rng.randn(d_e).astype(np.float32) * self.noise_std
            noise_j = self.rng.randn(d_e).astype(np.float32) * self.noise_std
            edge_emb[i, si] = signature + noise_i
            edge_emb[j, sj] = signature + noise_j

        # Normalise all edge embeddings to unit length
        norms = np.linalg.norm(edge_emb, axis=2, keepdims=True) + 1e-8
        edge_emb = (edge_emb / norms).astype(np.float32)

        return PuzzleData(
            grid_rows=self.grid_rows,
            grid_cols=self.grid_cols,
            num_pieces=N,
            piece_embeddings=piece_emb,
            edge_embeddings=edge_emb,
            true_positions=true_pos,
            true_adjacency=true_adj,
            edge_pairs=edge_pairs,
        )


def verify_puzzle(data: PuzzleData):
    """Sanity-check a generated puzzle (for debugging)."""
    N = data.num_pieces
    print(f"Puzzle: {data.grid_rows}x{data.grid_cols} = {N} pieces")
    print(f"Piece embed shape: {data.piece_embeddings.shape}")
    print(f"Edge embed shape:  {data.edge_embeddings.shape}")
    print(f"True adjacency pairs: {len(data.edge_pairs)}")

    # Check cosine similarity for matching vs non-matching edges
    match_sims = []
    non_match_sims = []

    visited = set()
    for (i, si, j, sj) in data.edge_pairs:
        key = (min(i, j), max(i, j))
        if key in visited:
            continue
        visited.add(key)
        sim = np.dot(data.edge_embeddings[i, si], data.edge_embeddings[j, sj])
        match_sims.append(sim)

    # Sample some non-matching pairs
    for _ in range(50):
        i = np.random.randint(N)
        j = np.random.randint(N)
        si = np.random.randint(4)
        sj = np.random.randint(4)
        if data.true_adjacency[i, j, si] == 0:
            sim = np.dot(data.edge_embeddings[i, si], data.edge_embeddings[j, sj])
            non_match_sims.append(sim)

    if match_sims:
        print(f"Matching edge similarity:     mean={np.mean(match_sims):.3f}  "
              f"min={np.min(match_sims):.3f}  max={np.max(match_sims):.3f}")
    if non_match_sims:
        print(f"Non-matching edge similarity: mean={np.mean(non_match_sims):.3f}  "
              f"min={np.min(non_match_sims):.3f}  max={np.max(non_match_sims):.3f}")


if __name__ == "__main__":
    puzzle = SyntheticPuzzle(grid_rows=3, grid_cols=3, seed=42)
    data = puzzle.generate()
    verify_puzzle(data)
