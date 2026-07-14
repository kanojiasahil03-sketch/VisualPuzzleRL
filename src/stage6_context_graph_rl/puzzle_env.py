import numpy as np
from pathlib import Path

from graph_memory import GraphMemory
from candidate_generator import CutCandidateGenerator
from edge_classifier import (
    EdgeClassifier,
    extract_batch_features,
)


class CutPuzzleEnv:
    """
    RL environment for simulated irregular cut-piece assembly.

    PPO does not receive true_edges in its observation.
    true_edges are used only for reward and evaluation during training.

    Candidate ordering remains based on the hand-designed final_score.

    For every candidate, PPO receives:
        final_score
        learned_probability
        uncertainty
        boundary_score
        colour_score
        texture_score
        context_score
        geometry_score
        valid
        degree_a
        degree_b
        same_component
        wrong_ratio
    """

    # Avoid repeatedly loading the same classifier from disk.
    _classifier_cache = {}

    def __init__(
        self,
        puzzle_dir="data/ppo_puzzles/puzzle_001",
        top_k=66,
        max_steps=80,
        seed=42,
        classifier_path="models/edge_classifier.pt",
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

        self.current_candidates = []
        self.learned_probabilities = np.array([], dtype=np.float32)

        self.step_count = 0
        self.wrong_budget = 12
        self.wrong_count = 0

        self.classifier_path = self._resolve_classifier_path(classifier_path)
        self.classifier = self._load_classifier(self.classifier_path)

    def _resolve_classifier_path(self, classifier_path):
        """
        Resolve classifier path relative to the project root.

        puzzle_env.py is located in:
            stage6_context_graph_rl/
        """
        path = Path(classifier_path)

        if not path.is_absolute():
            project_root = Path(__file__).resolve().parent
            path = project_root / path

        return path.resolve()

    @classmethod
    def _load_classifier(cls, classifier_path):
        """
        Load classifier once and reuse it across environment instances.
        """
        path_key = str(classifier_path)

        if path_key in cls._classifier_cache:
            return cls._classifier_cache[path_key]

        if not classifier_path.exists():
            raise FileNotFoundError(
                f"Edge classifier not found: {classifier_path}\n"
                "Train it first using:\n"
                "python3 scripts/train_edge_classifier.py"
            )

        classifier = EdgeClassifier.load(path_key)
        cls._classifier_cache[path_key] = classifier

        return classifier

    def _compute_learned_probabilities(self):
        """
        Compute one learned P(true edge) for every candidate.

        These probabilities remain aligned with current_candidates.
        Candidates remain ordered by hand-designed final_score.
        """
        if not self.current_candidates:
            self.learned_probabilities = np.array([], dtype=np.float32)
            return

        raw_features = extract_batch_features(self.current_candidates)

        probabilities = self.classifier.predict_proba_numpy(raw_features)

        self.learned_probabilities = np.asarray(
            probabilities,
            dtype=np.float32,
        )

        if len(self.learned_probabilities) != len(self.current_candidates):
            raise RuntimeError(
                "Classifier probability count does not match candidate count: "
                f"{len(self.learned_probabilities)} probabilities for "
                f"{len(self.current_candidates)} candidates."
            )

    def reset(self):
        self.graph.reset()

        self.step_count = 0
        self.wrong_budget = 12
        self.wrong_count = 0

        # CutCandidateGenerator already returns candidates ordered by
        # hand-designed final_score.
        self.current_candidates = self.generator.generate_candidates()

        # Compute one classifier probability per candidate.
        self._compute_learned_probabilities()

        return self._get_obs()

    def _candidate_features(self):
        """
        Build the candidate portion of the PPO observation.

        There are 13 features per candidate.
        """
        features = []

        for index, candidate in enumerate(self.current_candidates):
            valid = (
                1.0
                if self.graph.is_physically_valid(candidate)
                else 0.0
            )

            degree_a = (
                self.graph.degree(candidate.piece_a)
                / max(self.num_pieces - 1, 1)
            )

            degree_b = (
                self.graph.degree(candidate.piece_b)
                / max(self.num_pieces - 1, 1)
            )

            same_component = (
                1.0
                if self.graph.same_component(
                    candidate.piece_a,
                    candidate.piece_b,
                )
                else 0.0
            )

            wrong_ratio = (
                self.wrong_count
                / max(self.wrong_budget, 1)
            )

            learned_probability = float(
                self.learned_probabilities[index]
            )

            features.extend(
                [
                    # Existing handcrafted score remains first.
                    float(candidate.final_score),

                    # New classifier signal for this specific candidate.
                    learned_probability,

                    float(candidate.uncertainty),
                    float(candidate.boundary_score),
                    float(candidate.colour_score),
                    float(candidate.texture_score),
                    float(candidate.context_score),
                    float(candidate.geometry_score),

                    valid,
                    float(degree_a),
                    float(degree_b),
                    same_component,
                    float(wrong_ratio),
                ]
            )

        return features

    def _get_obs(self):
        graph_features = list(self.graph.graph_features())
        candidate_features = self._candidate_features()

        return np.asarray(
            graph_features + candidate_features,
            dtype=np.float32,
        )

    def get_action_mask(self):
        return np.asarray(
            [
                self.graph.is_physically_valid(candidate)
                for candidate in self.current_candidates
            ],
            dtype=bool,
        )

    def _is_true_candidate(self, candidate):
        return self.generator.is_true_pair(
            candidate.piece_a,
            candidate.piece_b,
        )

    def _count_correct_edges(self):
        correct = 0

        for edge in self.graph.edges:
            if self.generator.is_true_pair(
                edge.piece_a,
                edge.piece_b,
            ):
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

        action = int(action)
        candidate = self.current_candidates[action]

        valid = self.graph.is_physically_valid(candidate)
        is_true = self._is_true_candidate(candidate)

        learned_probability = float(
            self.learned_probabilities[action]
        )

        info["candidate_id"] = candidate.candidate_id
        info["piece_a"] = candidate.piece_a
        info["piece_b"] = candidate.piece_b
        info["valid"] = valid
        info["is_true"] = is_true
        info["score"] = candidate.final_score
        info["learned_probability"] = learned_probability
        info["uncertainty"] = candidate.uncertainty

        if not valid:
            self.wrong_count += 1
            reward = -3.0
            self.graph.reject_candidate(candidate)

        elif is_true:
            # Reward remains based on hand-designed final_score.
            reward = 1.0 + candidate.final_score

            self.graph.add_tentative_edge(candidate)
            self.graph.confirm_high_confidence_edges(
                threshold=0.85
            )

        else:
            self.wrong_count += 1

            # Existing escalating wrong penalty remains unchanged.
            reward = -1.0 - (0.35 * self.wrong_count)

            self.graph.reject_candidate(candidate)

        correct_edges = self._count_correct_edges()
        total_true_edges = len(self.true_edges)

        info["correct_edges"] = correct_edges
        info["total_true_edges"] = total_true_edges

        if correct_edges == total_true_edges:
            efficiency_bonus = max(
                0,
                self.wrong_budget - self.wrong_count,
            ) * 0.5

            reward += 10.0 + efficiency_bonus
            done = True

            info["solved"] = True
            info["efficiency_bonus"] = efficiency_bonus

        else:
            info["solved"] = False

        if self.wrong_count > self.wrong_budget:
            reward -= 5.0
            done = True

            info["failed_wrong_budget"] = True

        else:
            info["failed_wrong_budget"] = False

        info["wrong_count"] = self.wrong_count
        info["wrong_budget"] = self.wrong_budget

        if self.step_count >= self.max_steps:
            done = True
            info["reached_max_steps"] = True
        else:
            info["reached_max_steps"] = False

        return self._get_obs(), reward, done, info