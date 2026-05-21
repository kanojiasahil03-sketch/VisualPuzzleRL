import numpy as np
import gymnasium as gym
from gymnasium import spaces


class PuzzleEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, descriptors, compatibility_matrix,
                 correct_positions, n_samples=50, grid_size=3):
        super().__init__()
        self.descriptors   = descriptors
        self.matrix        = compatibility_matrix
        self.correct_pos   = correct_positions
        self.n_pieces      = len(descriptors)
        self.n_samples     = n_samples
        self.grid_size     = grid_size

        obs_size = self.n_pieces + 4 * n_samples + self.n_pieces * 4
        self.observation_space = spaces.Box(
            low=-1.0, high=2.0,
            shape=(obs_size,),
            dtype=np.float32
        )
        self.action_space = spaces.Discrete(self.n_pieces)

        self.board             = None
        self.piece_order       = None
        self.current_piece_idx = None
        self.steps             = 0

    def _get_edge_features(self, piece_idx):
        features = []
        for edge in self.descriptors[piece_idx]['edges']:
            norm   = np.array(edge['normalised'])
            y_devs = norm[:, 1]
            if len(y_devs) != self.n_samples:
                x_old  = np.linspace(0, 1, len(y_devs))
                x_new  = np.linspace(0, 1, self.n_samples)
                y_devs = np.interp(x_new, x_old, y_devs)
            features.append(y_devs)
        return np.concatenate(features).astype(np.float32)

    def _get_neighbour_scores(self, piece_idx):
        g      = self.grid_size
        n      = self.n_pieces
        scores = np.zeros((n, 4), dtype=np.float32)

        for pos in range(n):
            if self.board[pos] >= 0:
                continue
            row = pos // g
            col = pos % g
            neighbours = []
            if row > 0 and self.board[(row-1)*g+col] >= 0:
                neighbours.append(((row-1)*g+col, 2, 0))
            if col < g-1 and self.board[row*g+col+1] >= 0:
                neighbours.append((row*g+col+1, 3, 1))
            if row < g-1 and self.board[(row+1)*g+col] >= 0:
                neighbours.append(((row+1)*g+col, 0, 2))
            if col > 0 and self.board[row*g+col-1] >= 0:
                neighbours.append((row*g+col-1, 1, 3))

            for (nb_pos, nb_edge, our_edge) in neighbours:
                nb_piece = self.board[nb_pos]
                score    = self.matrix[piece_idx][nb_piece][our_edge][nb_edge]
                scores[pos][our_edge] = max(scores[pos][our_edge], score)

        return scores.flatten()

    def _get_obs(self):
        board_state = (self.board >= 0).astype(np.float32)

        if self.current_piece_idx < self.n_pieces:
            current_piece = self.piece_order[self.current_piece_idx]
            edge_features = self._get_edge_features(current_piece)
            nb_scores     = self._get_neighbour_scores(current_piece)
        else:
            edge_features = np.zeros(4 * self.n_samples, dtype=np.float32)
            nb_scores     = np.zeros(self.n_pieces * 4, dtype=np.float32)

        return np.concatenate([board_state, edge_features, nb_scores])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.board             = np.full(self.n_pieces, -1, dtype=np.int32)
        self.piece_order       = np.random.permutation(self.n_pieces)
        self.current_piece_idx = 0
        self.steps             = 0
        return self._get_obs(), {}

    def step(self, action):
        self.steps        += 1
        current_piece      = self.piece_order[self.current_piece_idx]

        if self.board[action] >= 0:
            reward = -0.5
        else:
            correct = self.correct_pos[current_piece]
            reward  = 1.0 if action == correct else -0.3
            self.board[action]      = current_piece
            self.current_piece_idx += 1

        reward -= 0.05

        terminated = self.current_piece_idx >= self.n_pieces
        truncated  = self.steps >= self.n_pieces * 3

        info = {
            'pieces_placed': self.current_piece_idx,
            'correct': int(sum(
                1 for i in range(self.n_pieces)
                if self.board[i] >= 0
                and self.board[i] == self.correct_pos.get(self.board[i], -2)
            ))
        }

        return self._get_obs(), reward, terminated, truncated, info