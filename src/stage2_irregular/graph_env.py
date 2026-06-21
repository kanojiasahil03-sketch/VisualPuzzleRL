"""
graph_env.py
Global graph-based RL environment for irregular puzzle assembly.

Key idea:
- Build a global compatibility graph: all piece-pair scores
- PPO sees top-K globally best unresolved pairs simultaneously
- PPO picks WHICH pair to commit (not just local candidates)
- This enables genuine global reasoning: contention detection,
  confidence propagation, conflict resolution

Action space = K = 20 (fixed regardless of N pieces)
Observation = top-K pairs x 5 features = 100 numbers (fixed)
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

TOP_K = 20   # how many global candidate pairs PPO sees
MAX_EDGES = 10


class GlobalGraphEnv(gym.Env):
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

        # Observation: top_k global pairs x 5 features each
        # Features per pair:
        # [score, score_rank, contention_a, contention_b, progress]
        obs_size = top_k * 5
        self.observation_space = spaces.Box(
            low=-1.0, high=2.0, shape=(obs_size,), dtype=np.float32)

        # Action: which of top_k pairs to commit
        self.action_space = spaces.Discrete(top_k)

        # Pre-compute full global graph (all valid piece-edge pairs)
        self._precompute_global_graph()

        # State
        self.placed   = None
        self.resolved = None
        self.steps    = 0
        self.correct_placed = 0

    def _precompute_global_graph(self):
        """
        Build the full graph: for every (piece_a, edge_a) that has a
        ground-truth partner, find its top candidate (piece_b, edge_b)
        and score. This is done once at init (fixed puzzle).
        """
        self.all_pairs = []  # (score, pa, ea, pb_candidate, eb_candidate)
        for pid in self.piece_ids:
            ia = self.id_to_idx[pid]
            for e in range(len(self.descriptors[pid])):
                # only consider edges that have a true partner
                if self.edge_adjacency.get((pid, e)) is None:
                    continue
                # find best candidate for this edge across all other pieces
                best_score, best_pc, best_ec = -1.0, -1, 0
                for pc in self.piece_ids:
                    if pc == pid:
                        continue
                    ic = self.id_to_idx[pc]
                    for ec in range(min(len(self.descriptors[pc]), self.max_edges)):
                        s = float(self.matrix[ia, ic, e, ec])
                        if s > best_score:
                            best_score, best_pc, best_ec = s, pc, ec
                if best_pc != -1:
                    self.all_pairs.append((best_score, pid, e, best_pc, best_ec))

        # Sort by score descending (greedy order)
        self.all_pairs.sort(reverse=True)

    def _find_corner_pieces(self, thresh=20):
        W, H = self.gen.W, self.gen.H
        corners = np.array([[0,0],[W,0],[0,H],[W,H]])
        corner_pieces = {}
        for p in self.gen.pieces:
            poly = p['polygon_straight']
            for ci, c in enumerate(corners):
                if np.linalg.norm(poly - c, axis=1).min() < thresh:
                    corner_pieces[ci] = p['idx']
        return corner_pieces

    def _get_active_pairs(self):
        """
        Get unresolved pairs where neither piece is placed
        OR one piece is placed and the other is not
        (i.e. still actionable).
        Sorted by score descending.
        """
        active = []
        for score, pa, ea, pb, eb in self.all_pairs:
            # Skip if this edge already resolved
            if (pa, ea) in self.resolved:
                continue
            # Skip if candidate piece already placed
            if pb in self.placed:
                continue
            active.append((score, pa, ea, pb, eb))
        return active

    def _compute_contention(self, active_pairs):
        """
        For each piece in active pairs, count how many pairs want it.
        High contention = multiple edges competing for same piece.
        """
        contention = {}
        for score, pa, ea, pb, eb in active_pairs:
            contention[pb] = contention.get(pb, 0) + 1
            contention[pa] = contention.get(pa, 0) + 1
        return contention

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.resolved = set()
        corners = self._find_corner_pieces()
        self.placed = set(corners.values())
        # Mark corner border edges as resolved
        for pid in self.placed:
            for e in range(len(self.descriptors[pid])):
                if self.edge_adjacency.get((pid, e)) is None:
                    self.resolved.add((pid, e))
        self.steps = 0
        self.correct_placed = 0
        return self._get_obs(), {}

    def _get_obs(self):
        obs = np.zeros(self.top_k * 5, dtype=np.float32)
        active = self._get_active_pairs()[:self.top_k * 3]  # wider pool
        if not active:
            return obs

        contention = self._compute_contention(active)
        max_cont = max(contention.values()) if contention else 1
        top = active[:self.top_k]
        n = len(top)

        for i, (score, pa, ea, pb, eb) in enumerate(top):
            obs[i*5]   = float(score)
            obs[i*5+1] = 1.0 - i / self.top_k          # rank (1=best, 0=worst)
            obs[i*5+2] = contention.get(pa, 0) / max_cont  # contention on pa
            obs[i*5+3] = contention.get(pb, 0) / max_cont  # contention on pb
            obs[i*5+4] = len(self.placed) / self.n_pieces   # progress

        return obs

    def step(self, action):
        self.steps += 1
        reward = -0.05

        active = self._get_active_pairs()

        if not active:
            return self._get_obs(), reward, True, False, {
                'correct_placed': self.correct_placed,
                'pieces_placed': len(self.placed),
                'n_pieces': self.n_pieces,
            }

        # Clamp action to valid range
        action = min(action, len(active) - 1)
        score, pa, ea, pb, eb = active[action]
        contention = self._compute_contention(active)

        # Check correctness
        true_partner = self.edge_adjacency.get((pa, ea))
        is_correct = true_partner is not None and true_partner[0] == pb
        if is_correct:
            reward += 1.0
            self.correct_placed += 1
        else:
            reward -= 0.3

        # Commit: place piece pb, mark edges resolved
        self.placed.add(pb)
        self.resolved.add((pa, ea))
        self.resolved.add((pb, eb))

        # Look-ahead bonus: reward if this commit REDUCES contention
        # i.e. committing pb frees up other pieces that were competing for pb
        if is_correct:
            active_after = self._get_active_pairs()
            contention_after = self._compute_contention(active_after)
            # bonus if pb was highly contested (resolving it helps others)
            contention_bonus = contention.get(pb, 0) / max(len(active) + 1, 1)
            reward += 0.2 * contention_bonus

        terminated = (len(self.placed) >= self.n_pieces or not self._get_active_pairs())
        truncated  = self.steps >= self.n_pieces * 5

        return self._get_obs(), reward, terminated, truncated, {
            'correct_placed': self.correct_placed,
            'pieces_placed': len(self.placed),
            'n_pieces': self.n_pieces,
        }
