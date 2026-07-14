import numpy as np

from env.graph_memory import GraphMemory
from env.candidate_generator import SyntheticCandidateGenerator


class IrregularPuzzleEnv:
    """
    First simple environment for context-graph RL.

    This version uses synthetic candidates.
    It does not solve images yet.
    It tests:
    - candidate actions
    - graph memory
    - reward
    - invalid/duplicate handling
    """

    def __init__(
        self,
        num_pieces=8,
        segments_per_piece=6,
        top_k=10,
        max_steps=20,
        seed=42
    ):
        self.num_pieces = num_pieces
        self.segments_per_piece = segments_per_piece
        self.top_k = top_k
        self.max_steps = max_steps
        self.seed = seed

        self.generator = SyntheticCandidateGenerator(
            num_pieces=num_pieces,
            segments_per_piece=segments_per_piece,
            seed=seed
        )

        self.graph = GraphMemory(num_pieces=num_pieces)

        self.true_edges = None
        self.all_candidates = None
        self.current_candidates = None
        self.step_count = 0

    def reset(self):
        self.graph.reset()
        self.step_count = 0

        self.true_edges = self.generator.generate_true_connections()

        self.all_candidates, self.true_edges = self.generator.generate_candidates(
            true_edges=self.true_edges,
            num_false_candidates=40
        )

        self.current_candidates = self.generator.top_k(
            self.all_candidates,
            self.top_k
        )

        return self._get_obs()

    def _is_true_candidate(self, candidate):
        return (
            (candidate.piece_a, candidate.piece_b) in self.true_edges or
            (candidate.piece_b, candidate.piece_a) in self.true_edges
        )

    def _candidate_features(self):
        features = []

        for c in self.current_candidates:
            valid = 1.0 if self.graph.is_physically_valid(c) else 0.0

            features.extend([
                c.final_score,
                c.uncertainty,
                c.boundary_score,
                c.colour_score,
                c.texture_score,
                c.context_score,
                c.geometry_score,
                valid
            ])

        return features

    def _get_obs(self):
        graph_features = self.graph.graph_features()
        candidate_features = self._candidate_features()

        obs = np.array(
            graph_features + candidate_features,
            dtype=np.float32
        )

        return obs

    def get_action_mask(self):
        mask = []

        for c in self.current_candidates:
            mask.append(self.graph.is_physically_valid(c))

        return np.array(mask, dtype=bool)

    def step(self, action):
        self.step_count += 1

        done = False
        info = {}

        if action < 0 or action >= len(self.current_candidates):
            reward = -1.0
            done = self.step_count >= self.max_steps
            return self._get_obs(), reward, done, info

        candidate = self.current_candidates[action]

        valid = self.graph.is_physically_valid(candidate)
        is_true = self._is_true_candidate(candidate)

        info["candidate_id"] = candidate.candidate_id
        info["piece_a"] = candidate.piece_a
        info["piece_b"] = candidate.piece_b
        info["valid"] = valid
        info["is_true"] = is_true
        info["score"] = candidate.final_score
        info["uncertainty"] = candidate.uncertainty

        if not valid:
            reward = -1.0
            self.graph.reject_candidate(candidate)

        elif is_true:
            reward = 1.0 + candidate.final_score
            self.graph.add_tentative_edge(candidate)
            self.graph.confirm_high_confidence_edges(threshold=0.80)

        else:
            reward = -0.5
            self.graph.reject_candidate(candidate)

        correct_edges = 0
        for edge in self.graph.edges:
            if (
                (edge.piece_a, edge.piece_b) in self.true_edges or
                (edge.piece_b, edge.piece_a) in self.true_edges
            ):
                correct_edges += 1

        total_true_edges = len(self.true_edges)

        if correct_edges == total_true_edges:
            reward += 5.0
            done = True
            info["solved"] = True
        else:
            info["solved"] = False

        if self.step_count >= self.max_steps:
            done = True

        return self._get_obs(), reward, done, info