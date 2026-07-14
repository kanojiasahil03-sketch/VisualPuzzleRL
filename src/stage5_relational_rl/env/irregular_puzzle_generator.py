"""
Irregular Puzzle Generator for Stage 5 Relational RL.

Creates puzzle pieces with VARIABLE numbers of edges (3-8+),
simulating scissor-cut irregular pieces.

Approach:
  1. Scatter N seed points in a unit square
  2. Compute Delaunay triangulation → adjacency graph
  3. Each piece's "edges" = its neighbor connections
  4. Matching edges get high cosine similarity embeddings
  5. Non-matching edges get low similarity

This replaces the regular 4-sided grid generator while keeping
the same interface the RL environment expects.
"""

import numpy as np
from scipy.spatial import Delaunay
from dataclasses import dataclass
from typing import Optional, List, Tuple, Dict


@dataclass
class IrregularPuzzleData:
    """All data for one irregular puzzle instance."""
    num_pieces: int
    max_edges: int                    # max edges any piece has (for padding)
    num_edges: np.ndarray             # (N,) actual edge count per piece
    piece_embeddings: np.ndarray      # (N, piece_embed_dim)
    edge_embeddings: np.ndarray       # (N, max_edges, edge_embed_dim) zero-padded
    # For each piece i, edge_neighbor[i][k] = j means edge k of piece i
    # corresponds to the boundary with piece j.  -1 if padded.
    edge_neighbor: np.ndarray         # (N, max_edges) int
    # Ground truth: adj_matrix[i,j] = 1 if pieces i,j are true neighbours
    adj_matrix: np.ndarray            # (N, N) float32
    # For matching: edge_match_map[(i, k)] = (j, m) means
    # piece i edge k matches piece j edge m
    edge_match_map: dict
    # Piece positions (for optional visualisation)
    piece_positions: np.ndarray       # (N, 2) seed point locations


class IrregularPuzzleGenerator:
    """
    Generates irregular puzzle pieces using Delaunay triangulation.

    Each piece has a variable number of edges corresponding to its
    Delaunay neighbours. This simulates scissor-cut puzzles where
    pieces have 3-8+ sides of varying shapes.
    """

    def __init__(
        self,
        num_pieces: int = 9,
        piece_embed_dim: int = 32,
        edge_embed_dim: int = 16,
        noise_std: float = 0.1,
        max_edges: int = 8,
        seed: Optional[int] = None,
    ):
        self.num_pieces = num_pieces
        self.piece_embed_dim = piece_embed_dim
        self.edge_embed_dim = edge_embed_dim
        self.noise_std = noise_std
        self.fixed_max_edges = max_edges
        self.rng = np.random.RandomState(seed)

    def _generate_points(self) -> np.ndarray:
        """
        Generate well-spread seed points using a jittered grid.
        This avoids degenerate Delaunay triangulations from pure random points.
        """
        N = self.num_pieces
        # Approximate grid
        cols = int(np.ceil(np.sqrt(N)))
        rows = int(np.ceil(N / cols))

        points = []
        for r in range(rows):
            for c in range(cols):
                if len(points) >= N:
                    break
                # Grid position + jitter
                x = (c + 0.5) / cols + self.rng.uniform(-0.3 / cols, 0.3 / cols)
                y = (r + 0.5) / rows + self.rng.uniform(-0.3 / rows, 0.3 / rows)
                points.append([np.clip(x, 0.05, 0.95), np.clip(y, 0.05, 0.95)])

        return np.array(points[:N])

    def _compute_adjacency(self, points: np.ndarray) -> Dict[int, List[int]]:
        """
        Compute adjacency from Delaunay triangulation.
        Returns dict: piece_id -> list of neighbor piece_ids (ordered).
        """
        N = len(points)

        if N < 3:
            # Handle tiny puzzles (2 pieces)
            if N == 2:
                return {0: [1], 1: [0]}
            return {0: []}

        tri = Delaunay(points)
        neighbors: Dict[int, set] = {i: set() for i in range(N)}

        for simplex in tri.simplices:
            for i in range(3):
                for j in range(i + 1, 3):
                    a, b = simplex[i], simplex[j]
                    neighbors[a].add(b)
                    neighbors[b].add(a)

        # Convert to sorted lists for deterministic ordering
        return {i: sorted(list(nbrs)) for i, nbrs in neighbors.items()}

    def generate(self) -> IrregularPuzzleData:
        """Generate one irregular puzzle instance."""
        N = self.num_pieces
        d_p = self.piece_embed_dim
        d_e = self.edge_embed_dim

        # --- Generate points and adjacency ---
        points = self._generate_points()
        neighbors = self._compute_adjacency(points)

        # --- Compute edge counts, enforce fixed max_edges ---
        raw_edges = [len(neighbors[i]) for i in range(N)]
        max_edges = self.fixed_max_edges

        # Clamp any piece with more edges than max_edges (rare, but possible)
        for i in range(N):
            if raw_edges[i] > max_edges:
                neighbors[i] = neighbors[i][:max_edges]
                raw_edges[i] = max_edges

        num_edges = np.array(raw_edges, dtype=np.int32)

        # --- Piece embeddings: random unit vectors ---
        piece_emb = self.rng.randn(N, d_p).astype(np.float32)
        piece_emb /= np.linalg.norm(piece_emb, axis=1, keepdims=True) + 1e-8

        # --- Adjacency matrix ---
        adj_matrix = np.zeros((N, N), dtype=np.float32)
        for i, nbrs in neighbors.items():
            for j in nbrs:
                adj_matrix[i, j] = 1.0

        # --- Edge neighbor mapping (padded) ---
        edge_neighbor = np.full((N, max_edges), -1, dtype=np.int32)
        for i in range(N):
            for k, j in enumerate(neighbors[i]):
                edge_neighbor[i, k] = j

        # --- Edge match map ---
        # edge k of piece i matches edge m of piece j
        edge_match_map = {}
        for i in range(N):
            for k, j in enumerate(neighbors[i]):
                # Find which edge index of j corresponds to i
                m = neighbors[j].index(i)
                edge_match_map[(i, k)] = (j, m)

        # --- Edge embeddings ---
        # Each pair of matching edges shares a signature
        edge_emb = self.rng.randn(N, max_edges, d_e).astype(np.float32)

        visited_pairs = set()
        for (i, k), (j, m) in edge_match_map.items():
            pair_key = (min(i, j), max(i, j))
            if pair_key in visited_pairs:
                continue
            visited_pairs.add(pair_key)

            # Shared signature
            signature = self.rng.randn(d_e).astype(np.float32)
            signature /= np.linalg.norm(signature) + 1e-8

            edge_emb[i, k] = signature + self.rng.randn(d_e).astype(np.float32) * self.noise_std
            edge_emb[j, m] = signature + self.rng.randn(d_e).astype(np.float32) * self.noise_std

        # Zero out padded edges
        for i in range(N):
            edge_emb[i, num_edges[i]:] = 0.0

        # Normalise non-zero edges
        for i in range(N):
            for k in range(num_edges[i]):
                norm = np.linalg.norm(edge_emb[i, k])
                if norm > 1e-8:
                    edge_emb[i, k] /= norm

        return IrregularPuzzleData(
            num_pieces=N,
            max_edges=max_edges,
            num_edges=num_edges,
            piece_embeddings=piece_emb,
            edge_embeddings=edge_emb.astype(np.float32),
            edge_neighbor=edge_neighbor,
            adj_matrix=adj_matrix,
            edge_match_map=edge_match_map,
            piece_positions=points,
        )


def verify_irregular_puzzle(data: IrregularPuzzleData):
    """Sanity-check an irregular puzzle."""
    N = data.num_pieces
    print(f"Irregular Puzzle: {N} pieces")
    print(f"Max edges: {data.max_edges}")
    print(f"Edge counts: {data.num_edges}  (mean={data.num_edges.mean():.1f})")
    print(f"Total adjacency pairs: {int(data.adj_matrix.sum())//2}")
    print(f"Edge match pairs: {len(data.edge_match_map)//2}")

    # Check edge similarity
    match_sims = []
    non_match_sims = []

    visited = set()
    for (i, k), (j, m) in data.edge_match_map.items():
        pair_key = (min(i, j), max(i, j))
        if pair_key in visited:
            continue
        visited.add(pair_key)
        sim = float(np.dot(data.edge_embeddings[i, k], data.edge_embeddings[j, m]))
        match_sims.append(sim)

    # Sample non-matching
    for _ in range(100):
        i = np.random.randint(N)
        j = np.random.randint(N)
        if i == j or data.adj_matrix[i, j] == 0:
            ki = np.random.randint(data.num_edges[i])
            kj = np.random.randint(max(data.num_edges[j], 1))
            if kj < data.num_edges[j]:
                sim = float(np.dot(data.edge_embeddings[i, ki], data.edge_embeddings[j, kj]))
                non_match_sims.append(sim)

    if match_sims:
        print(f"Matching edge similarity:     mean={np.mean(match_sims):.3f}  "
              f"min={np.min(match_sims):.3f}  max={np.max(match_sims):.3f}")
    if non_match_sims:
        print(f"Non-matching edge similarity: mean={np.mean(non_match_sims):.3f}  "
              f"min={np.min(non_match_sims):.3f}  max={np.max(non_match_sims):.3f}")

    # Print piece details
    print(f"\nPiece edge details:")
    for i in range(min(N, 6)):
        nbrs = [data.edge_neighbor[i, k] for k in range(data.num_edges[i])]
        print(f"  Piece {i}: {data.num_edges[i]} edges, neighbors={nbrs}")


if __name__ == "__main__":
    gen = IrregularPuzzleGenerator(num_pieces=9, seed=42)
    data = gen.generate()
    verify_irregular_puzzle(data)
