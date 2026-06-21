import numpy as np
import gymnasium as gym
from gymnasium import spaces


class BinaryEdgeEnv(gym.Env):
    """
    Binary RL Classifier for puzzle edge matching.

    Agent sees two edges and decides:
    Action 0 = REJECT (these edges do not fit)
    Action 1 = ACCEPT (these edges fit together)

    Observation: fixed 107 values regardless of puzzle size.
    Same trained model works on 9 pieces or 10,000 pieces.
    """

    metadata = {"render_modes": []}

    def __init__(self, descriptors, compatibility_matrix,
                 correct_adjacency, n_samples=50, neg_ratio=1):
        super().__init__()

        self.descriptors       = descriptors
        self.matrix            = compatibility_matrix
        self.correct_adjacency = correct_adjacency
        self.n_pieces          = len(descriptors)
        self.n_samples         = n_samples
        self.neg_ratio         = neg_ratio  # negatives per positive

        # Fixed observation: edge_A (50) + edge_B (50) + score (1)
        # + colour_A (3) + colour_B (3) = 107
        self.observation_space = spaces.Box(
            low=-2.0, high=2.0, shape=(107,), dtype=np.float32)

        # Binary action: 0=reject, 1=accept
        self.action_space = spaces.Discrete(2)

        # Build training pairs
        self.pos_pairs = []  # (piece_i, edge_i, piece_j, edge_j) — true matches
        self.neg_pairs = []  # false matches
        self._build_pairs()

        self.all_pairs    = []
        self.current_pair = None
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

    def _get_edge_colour(self, piece_idx, edge_idx):
        edge   = self.descriptors[piece_idx]['edges'][edge_idx]
        strip  = np.array(edge['colour_strip'], dtype=np.float32)
        if strip.size == 0:
            return np.zeros(3, dtype=np.float32)
        mean = strip.reshape(-1, 3).mean(axis=0) / 255.0
        return mean.astype(np.float32)

    def _build_pairs(self):
        """Build positive (true match) and negative (false match) pairs."""
        self.pos_pairs = []
        self.neg_pairs = []

        for (pi, ei), (pj, ej) in self.correct_adjacency.items():
            if pi < pj:  # avoid duplicates
                self.pos_pairs.append((pi, ei, pj, ej))

        # Negatives: random wrong pairs
        all_edges = [(p, e) for p in range(self.n_pieces)
                     for e in range(4)
                     if not self.descriptors[p]['edges'][e]['is_border']]

        np.random.seed(42)
        for (pi, ei, pj, ej) in self.pos_pairs:
            for _ in range(self.neg_ratio):
                # Pick random edge that is NOT the correct match
                while True:
                    pk, ek = all_edges[np.random.randint(len(all_edges))]
                    if (pk, ek) != (pj, ej) and (pk, ek) != (pi, ei):
                        self.neg_pairs.append((pi, ei, pk, ek))
                        break

    def _make_obs(self, pi, ei, pj, ej):
        """Build 107-value observation for a pair of edges."""
        y_a     = self._get_edge_y(pi, ei)
        y_b     = self._get_edge_y(pj, ej)
        score   = np.array([self.matrix[pi][pj][ei][ej]], dtype=np.float32)
        colour_a = self._get_edge_colour(pi, ei)
        colour_b = self._get_edge_colour(pj, ej)

        # Mirror edge B for comparison
        y_b_mirror = -y_b[::-1]

        return np.concatenate([y_a, y_b_mirror, score, colour_a, colour_b])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = np.random.default_rng(seed)

        # Mix positive and negative pairs
        pos = [(p, 1) for p in self.pos_pairs]
        neg = [(p, 0) for p in self.neg_pairs]
        self.all_pairs = pos + neg
        rng.shuffle(self.all_pairs)

        self.steps        = 0
        self.current_idx  = 0
        pair, label       = self.all_pairs[self.current_idx]
        self.current_pair = (pair, label)

        return self._make_obs(*pair), {}

    def step(self, action):
        self.steps += 1
        pair, label = self.current_pair

        # Reward
        if action == label:
            reward = 1.0   # correct decision
        else:
            reward = -1.0  # wrong decision

        # Move to next pair
        self.current_idx += 1
        terminated = self.current_idx >= len(self.all_pairs)
        truncated  = False

        if not terminated:
            pair, label      = self.all_pairs[self.current_idx]
            self.current_pair = (pair, label)
            obs = self._make_obs(*pair)
        else:
            obs = np.zeros(107, dtype=np.float32)

        info = {
            'correct': int(action == label),
            'label':   label,
        }

        return obs, reward, terminated, truncated, info