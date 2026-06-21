"""
irregular_env.py  v2
RL environment for irregular puzzle assembly.

Design:
- Frontier edge chosen deterministically (highest compatibility score first)
- PPO chooses WHICH of top-K candidate pieces to place on that edge
- Action space = K = 5 (constant regardless of N pieces)
- This gives PPO a real decision: override greedy when scores are ambiguous
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

TOP_K = 5
MAX_EDGES = 10


class IrregularPuzzleEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, generator, descriptors, compatibility_matrix,
                 piece_ids, edge_adjacency, top_k=TOP_K, max_edges=MAX_EDGES):
        super().__init__()
        self.gen            = generator
        self.descriptors    = descriptors
        self.matrix         = compatibility_matrix
        self.piece_ids      = piece_ids
        self.id_to_idx      = {pid: i for i, pid in enumerate(piece_ids)}
        self.edge_adjacency = edge_adjacency
        self.top_k          = top_k
        self.max_edges      = max_edges
        self.n_pieces       = len(piece_ids)

        # Observation: top_k candidates for current frontier edge
        # Per candidate: [compat_score, score_rank, already_placed_flag]
        # + global: [progress, frontier_size_norm, score_gap_top2]
        # = top_k * 3 + 3
        obs_size = top_k * 3 + 3
        self.observation_space = spaces.Box(
            low=-1.0, high=2.0, shape=(obs_size,), dtype=np.float32)
        self.action_space = spaces.Discrete(top_k)

        self.placed        = None
        self.resolved      = None
        self.current_edge  = None
        self.candidates    = None
        self.steps         = 0
        self.correct_placed = 0

    def _find_corner_pieces(self, thresh=20):
        W, H = self.gen.W, self.gen.H
        image_corners = np.array([[0,0],[W,0],[0,H],[W,H]])
        corner_pieces = {}
        for p in self.gen.pieces:
            poly = p['polygon_straight']
            for ci, corner in enumerate(image_corners):
                dists = np.linalg.norm(poly - corner, axis=1)
                if dists.min() < thresh:
                    corner_pieces[ci] = p['idx']
        return corner_pieces

    def _open_edges(self, piece_id):
        open_e = []
        for e in range(len(self.descriptors[piece_id])):
            if self.edge_adjacency.get((piece_id, e)) is None:
                continue  # border edge
            if (piece_id, e) in self.resolved:
                continue
            open_e.append(e)
        return open_e

    def _get_top_k_candidates(self, piece_id, edge_idx):
        """
        Find top-K unplaced pieces by compatibility score for
        (piece_id, edge_idx). Returns list of (score, piece_id, edge_idx).
        """
        ia = self.id_to_idx[piece_id]
        scores = []
        for pc in self.piece_ids:
            if pc in self.placed:
                continue
            ic = self.id_to_idx[pc]
            best_s, best_e = -1.0, 0
            for ec in range(min(len(self.descriptors[pc]), self.max_edges)):
                s = float(self.matrix[ia, ic, edge_idx, ec])
                if s > best_s:
                    best_s, best_e = s, ec
            scores.append((best_s, pc, best_e))
        scores.sort(reverse=True)
        top = scores[:self.top_k]
        # Pad with dummy entries
        while len(top) < self.top_k:
            top.append((-1.0, -1, 0))
        return top

    def _best_frontier_edge(self):
        """
        Pick the highest-confidence open frontier edge (deterministic).
        Returns (piece_id, edge_idx, top_k_candidates) or None if done.
        """
        best_score, best_edge, best_cands = -2.0, None, None
        for pid in self.placed:
            for e in self._open_edges(pid):
                cands = self._get_top_k_candidates(pid, e)
                score = cands[0][0] if cands[0][1] != -1 else -1.0
                if score > best_score:
                    best_score = score
                    best_edge = (pid, e)
                    best_cands = cands
        return best_edge, best_cands

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.resolved = set()
        corners = self._find_corner_pieces()
        self.placed = set(corners.values())
        self.steps = 0
        self.correct_placed = 0
        self.current_edge, self.candidates = self._best_frontier_edge()
        return self._get_obs(), {}

    def _get_obs(self):
        obs = np.zeros(self.top_k * 3 + 3, dtype=np.float32)
        if self.candidates is None:
            return obs

        # Candidate features
        for i, (score, pc, ec) in enumerate(self.candidates):
            obs[i*3]   = max(score, 0.0)
            obs[i*3+1] = 1.0 - i / self.top_k          # rank hint (1=best, 0=worst)
            obs[i*3+2] = 1.0 if pc in self.placed else 0.0  # already placed?

        # Global features
        top2_gap = 0.0
        if self.candidates[0][1] != -1 and self.candidates[1][1] != -1:
            top2_gap = self.candidates[0][0] - self.candidates[1][0]

        obs[self.top_k*3]   = len(self.placed) / self.n_pieces  # progress
        obs[self.top_k*3+1] = top2_gap                           # ambiguity signal
        obs[self.top_k*3+2] = self.candidates[0][0]             # best score
        return obs

    def step(self, action):
        self.steps += 1
        reward = -0.05

        if self.current_edge is None:
            return self._get_obs(), reward, True, False, {
                'correct_placed': self.correct_placed,
                'pieces_placed': len(self.placed),
                'n_pieces': self.n_pieces,
            }

        pid, e = self.current_edge
        score, chosen_pc, chosen_ec = self.candidates[action]

        if chosen_pc == -1 or chosen_pc in self.placed:
            reward -= 0.5  # invalid action
        else:
            true_partner = self.edge_adjacency.get((pid, e))
            if true_partner is not None and true_partner[0] == chosen_pc:
                reward += 1.0
                self.correct_placed += 1
            else:
                reward -= 0.3

            # Commit placement
            self.placed.add(chosen_pc)
            self.resolved.add((pid, e))
            self.resolved.add((chosen_pc, chosen_ec))

        # Next frontier edge
        self.current_edge, self.candidates = self._best_frontier_edge()

        terminated = (len(self.placed) >= self.n_pieces or
                      self.current_edge is None)
        truncated  = self.steps >= self.n_pieces * 3

        return self._get_obs(), reward, terminated, truncated, {
            'correct_placed': self.correct_placed,
            'pieces_placed': len(self.placed),
            'n_pieces': self.n_pieces,
        }
