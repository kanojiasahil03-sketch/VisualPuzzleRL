"""
progressive_env.py  — Stage 2 Progressive Assembly PPO
Simplified observation: K scores + K rank_hints + K placed_flags
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

TOP_K = 5

class ProgressiveEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, descriptors, compatibility_matrix,
                 correct_adjacency, n_samples=50, top_k=TOP_K):
        super().__init__()
        self.descriptors       = descriptors
        self.matrix            = compatibility_matrix
        self.correct_adjacency = correct_adjacency
        self.n_pieces          = len(descriptors)
        self.n_samples         = n_samples
        self.top_k             = top_k

        # Simplified observation: scores + normalised ranks + placed flags
        # Total = K + K + K = 15
        obs_size = top_k * 3
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(obs_size,), dtype=np.float32)
        self.action_space = spaces.Discrete(top_k)

        self.placed        = None
        self.adjacency     = None
        self.open_edges    = None
        self.current_edge  = None
        self.candidates    = None
        self.correct_placed = 0
        self.steps         = 0

    def _get_top_k_candidates(self, cur_piece, cur_edge):
        scores = []
        for j in range(self.n_pieces):
            if j in self.placed:
                continue
            best_score, best_edge = -1, 0
            for e in range(4):
                s = self.matrix[cur_piece][j][cur_edge][e]
                if s > best_score:
                    best_score, best_edge = s, e
            scores.append((best_score, j, best_edge))
        scores.sort(reverse=True)
        top = scores[:self.top_k]
        while len(top) < self.top_k:
            top.append((-1.0, -1, 0))
        return top  # (score, piece_idx, edge_idx)

    def _get_obs(self):
        if self.current_edge is None or self.candidates is None:
            return np.zeros(self.top_k * 3, dtype=np.float32)

        scores  = []
        ranks   = []
        placed  = []
        for i, (score, piece_idx, _) in enumerate(self.candidates):
            scores.append(max(score, 0.0))
            ranks.append(1.0 - i / self.top_k)   # 1.0 → 0.0
            placed.append(1.0 if piece_idx in self.placed or piece_idx == -1 else 0.0)

        return np.array(scores + ranks + placed, dtype=np.float32)

    def _get_open_edges(self, piece_idx):
        open_edges = []
        for edge_idx, edge in enumerate(self.descriptors[piece_idx]['edges']):
            if edge['is_border']:
                continue
            if (piece_idx, edge_idx) not in self.adjacency:
                open_edges.append((piece_idx, edge_idx))
        return open_edges

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.placed         = {0}
        self.adjacency      = {}
        self.correct_placed = 0
        self.steps          = 0
        self.open_edges     = self._get_open_edges(0)
        if self.open_edges:
            self.current_edge = self.open_edges[0]
            cp, ce = self.current_edge
            self.candidates = self._get_top_k_candidates(cp, ce)
        else:
            self.current_edge = None
            self.candidates   = None
        return self._get_obs(), {}

    def step(self, action):
        self.steps += 1
        reward = -0.05

        if self.current_edge is None:
            return self._get_obs(), reward, True, False, {
                'pieces_placed': self.correct_placed, 'n_pieces': self.n_pieces}

        cur_piece, cur_edge = self.current_edge
        score, chosen_piece, chosen_edge = self.candidates[action]

        if chosen_piece == -1 or chosen_piece in self.placed:
            reward += -0.5
        else:
            correct = self.correct_adjacency.get((cur_piece, cur_edge))
            if correct is not None and correct[0] == chosen_piece:
                reward += 1.0
                self.correct_placed += 1
            else:
                reward += -0.3
            self.placed.add(chosen_piece)
            self.adjacency[(cur_piece, cur_edge)] = (chosen_piece, chosen_edge)
            self.adjacency[(chosen_piece, chosen_edge)] = (cur_piece, cur_edge)
            self.open_edges.extend(self._get_open_edges(chosen_piece))

        self.open_edges = [e for e in self.open_edges
                           if e != self.current_edge and e not in self.adjacency]

        if self.open_edges:
            self.current_edge = self.open_edges[0]
            cp, ce = self.current_edge
            self.candidates = self._get_top_k_candidates(cp, ce)
        else:
            self.current_edge = None
            self.candidates   = None

        terminated = (len(self.placed) >= self.n_pieces or self.current_edge is None)
        truncated  = self.steps >= self.n_pieces * 10

        return self._get_obs(), reward, terminated, truncated, {
            'pieces_placed': self.correct_placed, 'n_pieces': self.n_pieces}
