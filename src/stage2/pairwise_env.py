import numpy as np
import gymnasium as gym
from gymnasium import spaces


class PairwiseEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, descriptors, compatibility_matrix,
                 correct_adjacency, n_samples=50):
        super().__init__()
        self.descriptors       = descriptors
        self.matrix            = compatibility_matrix
        self.correct_adjacency = correct_adjacency
        self.n_pieces          = len(descriptors)
        self.n_samples         = n_samples

        obs_size = n_samples + self.n_pieces * n_samples + self.n_pieces
        self.observation_space = spaces.Box(
            low=-2.0, high=2.0, shape=(obs_size,), dtype=np.float32)
        self.action_space = spaces.Discrete(self.n_pieces)

        self.placed       = None
        self.adjacency    = None
        self.open_edges   = None
        self.current_edge = None
        self.steps        = 0

    def _get_edge_y(self, piece_idx, edge_idx):
        edge = self.descriptors[piece_idx]['edges'][edge_idx]
        norm = np.array(edge['normalised'])
        y    = norm[:, 1]
        if len(y) != self.n_samples:
            x_old = np.linspace(0, 1, len(y))
            x_new = np.linspace(0, 1, self.n_samples)
            y     = np.interp(x_new, x_old, y)
        return y.astype(np.float32)

    def _best_edge_for_piece(self, piece_idx, target_edge_desc):
        best_score = -1
        best_edge  = 0
        target_piece = target_edge_desc[0]
        target_edge  = target_edge_desc[1]
        for e in range(4):
            score = self.matrix[target_piece][piece_idx][target_edge][e]
            if score > best_score:
                best_score = score
                best_edge  = e
        return best_edge, best_score

    def _get_obs(self):
        if self.current_edge is None:
            return np.zeros(
                self.n_samples + self.n_pieces * self.n_samples + self.n_pieces,
                dtype=np.float32)
        cur_piece, cur_edge = self.current_edge
        cur_y = self._get_edge_y(cur_piece, cur_edge)
        candidate_ys  = []
        compat_scores = []
        for piece_idx in range(self.n_pieces):
            if piece_idx in self.placed:
                candidate_ys.append(np.zeros(self.n_samples, dtype=np.float32))
                compat_scores.append(0.0)
            else:
                best_edge, best_score = self._best_edge_for_piece(
                    piece_idx, self.current_edge)
                candidate_ys.append(self._get_edge_y(piece_idx, best_edge))
                compat_scores.append(best_score)
        return np.concatenate([
            cur_y,
            np.concatenate(candidate_ys),
            np.array(compat_scores, dtype=np.float32)
        ])

    def _get_open_edges(self, piece_idx):
        open_edges = []
        desc = self.descriptors[piece_idx]
        for edge_idx, edge in enumerate(desc['edges']):
            if edge['is_border']:
                continue
            if (piece_idx, edge_idx) not in self.adjacency:
                open_edges.append((piece_idx, edge_idx))
        return open_edges

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.placed       = {0}
        self.adjacency    = {}
        self.steps        = 0
        self.open_edges   = self._get_open_edges(0)
        self.current_edge = self.open_edges[0] if self.open_edges else None
        return self._get_obs(), {}

    def step(self, action):
        self.steps += 1
        reward = -0.05

        if self.current_edge is None:
            return self._get_obs(), reward, True, False, {}

        cur_piece, cur_edge = self.current_edge

        if action in self.placed:
            reward += -0.5
        else:
            best_edge, _ = self._best_edge_for_piece(action, self.current_edge)
            correct_match = self.correct_adjacency.get((cur_piece, cur_edge))
            if correct_match is not None and correct_match[0] == action:
                reward += 1.0
            else:
                reward += -0.3
            self.placed.add(action)
            self.adjacency[(cur_piece, cur_edge)] = (action, best_edge)
            self.adjacency[(action, best_edge)]   = (cur_piece, cur_edge)
            new_open = self._get_open_edges(action)
            self.open_edges.extend(new_open)

        self.open_edges = [e for e in self.open_edges
                           if e != self.current_edge
                           and e not in self.adjacency]

        self.current_edge = self.open_edges[0] if self.open_edges else None

        terminated = (len(self.placed) >= self.n_pieces
                      or self.current_edge is None)
        truncated  = self.steps >= self.n_pieces * 8

        return self._get_obs(), reward, terminated, truncated, {
            'pieces_placed': len(self.placed),
            'n_pieces':      self.n_pieces,
        }