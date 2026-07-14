import numpy as np

from env.graph_memory import GraphMemory
from env.cut_candidate_generator import CutCandidateGenerator


class CutPuzzleEnv:
    """
    RL environment for simulated irregular cut-piece assembly.

    Action:
        choose one candidate connection

    Observation:
        graph features + candidate features

    Reward:
        metadata true_edges are used only for reward/evaluation.
    """

    def __init__(
        self,
        puzzle_dir="data/ppo_puzzles/puzzle_001",
        top_k=66,
        max_steps=80,
        seed=42,
    ):
        self.puzzle_dir = puzzle_dir
        self.top_k = top_k
        self.max_steps = max_steps
        self.seed = seed

        self.generator = CutCandidateGenerator(
            puzzle_dir=puzzle_dir,
            top_k=top_k,
            seed=seed,
        )

        self.num_pieces = len(self.generator.pieces)
        self.true_edges = self.generator.true_edges

        self.graph = GraphMemory(num_pieces=self.num_pieces)

        self.current_candidates = None
        self.step_count = 0

    def reset(self):
        self.graph.reset()
        self.step_count = 0

        self.current_candidates = self.generator.generate_candidates()

        return self._get_obs()

    def _candidate_features(self):
        features = []

        for c in self.current_candidates:
            valid = 1.0 if self.graph.is_physically_valid(c) else 0.0

            features.extend(
                [
                    c.final_score,
                    c.uncertainty,
                    c.boundary_score,
                    c.colour_score,
                    c.texture_score,
                    c.context_score,
                    c.geometry_score,
                    valid,
                ]
            )

        return features

    def _get_obs(self):
        graph_features = self.graph.graph_features()
        candidate_features = self._candidate_features()

        return np.array(graph_features + candidate_features, dtype=np.float32)

    def get_action_mask(self):
        return np.array(
            [self.graph.is_physically_valid(c) for c in self.current_candidates],
            dtype=bool,
        )

    def _is_true_candidate(self, candidate):
        return self.generator.is_true_pair(candidate.piece_a, candidate.piece_b)

    def _count_correct_edges(self):
        correct = 0

        for edge in self.graph.edges:
            if self.generator.is_true_pair(edge.piece_a, edge.piece_b):
                correct += 1

        return correct

    def step(self, action):
        self.step_count += 1
        done = False
        info = {}

        if action < 0 or action >= len(self.current_candidates):
            reward = -1.0
            done = self.step_count >= self.max_steps
            return self._get_obs(), reward, done, info

        candidate = self.current_candidates[int(action)]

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
            self.graph.confirm_high_confidence_edges(threshold=0.85)

        else:
            reward = -0.5
            self.graph.reject_candidate(candidate)

        correct_edges = self._count_correct_edges()
        total_true_edges = len(self.true_edges)

        info["correct_edges"] = correct_edges
        info["total_true_edges"] = total_true_edges

        if correct_edges == total_true_edges:
            reward += 10.0
            done = True
            info["solved"] = True
        else:
            info["solved"] = False

        if self.step_count >= self.max_steps:
            done = True

        return self._get_obs(), reward, done, info