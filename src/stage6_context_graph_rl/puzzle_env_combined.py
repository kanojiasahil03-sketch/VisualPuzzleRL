import numpy as np
import torch
from pathlib import Path

from candidate_generator import CutCandidateGenerator
from combined_edge_classifier import (
    CombinedEdgeClassifier,
    candidate_feature_vector,
)
from graph_memory import GraphMemory
from visual_context_model import (
    VisualContextModel,
    preprocess_piece,
)


class CutPuzzleEnv:
    """
    RL environment for non-privileged irregular puzzle assembly.

    Ground-truth true_edges are used only for:
        - reward calculation
        - training evaluation

    Ground-truth edges are not included in the PPO observation.

    Candidate ordering uses the handcrafted no-bbox final_score.

    For every candidate, PPO receives 13 features:
        1. no-bbox final_score
        2. combined_probability
        3. uncertainty
        4. boundary_score
        5. colour_score
        6. texture_score
        7. context_score
        8. geometry_score
        9. valid
        10. degree_a
        11. degree_b
        12. same_component
        13. wrong_ratio
    """

    # Avoid repeatedly loading the same models from disk.
    _visual_model_cache = {}
    _combined_model_cache = {}

    def __init__(
        self,
        puzzle_dir="data/ppo_puzzles/train/puzzle_000",
        top_k=66,
        max_steps=80,
        seed=42,
        visual_model_path="models/visual_context_clean_split.pt",
        # combined_model_path="models/combined_resnet_no_bbox.pt",
        combined_model_path="models/combined_resnet_no_bbox_strict_clean.pt",
    ):
        self.puzzle_dir = puzzle_dir
        self.top_k = top_k
        self.max_steps = max_steps
        self.seed = seed

        # Generate candidates using the non-privileged no-bbox score.
        self.generator = CutCandidateGenerator(
            puzzle_dir=puzzle_dir,
            top_k=top_k,
            seed=seed,
            scoring_mode="no_bbox",
        )

        self.num_pieces = len(self.generator.pieces)
        self.true_edges = self.generator.true_edges

        self.graph = GraphMemory(num_pieces=self.num_pieces)

        self.current_candidates = []
        self.combined_probabilities = np.array([], dtype=np.float32)

        self.step_count = 0
        self.wrong_budget = 12
        self.wrong_count = 0

        self.visual_model_path = self._resolve_model_path(visual_model_path)
        self.combined_model_path = self._resolve_model_path(combined_model_path)

        self.visual_model = self._load_visual_model(self.visual_model_path)
        self.combined_model = self._load_combined_model(self.combined_model_path)

    def _resolve_model_path(self, model_path):
        """Resolve a model path relative to the Stage 6 project directory."""
        path = Path(model_path)

        if not path.is_absolute():
            project_root = Path(__file__).resolve().parent
            path = project_root / path

        return path.resolve()

    @classmethod
    def _load_visual_model(cls, model_path):
        """Load and cache the frozen ResNet18 visual-context model."""
        path_key = str(model_path)

        if path_key in cls._visual_model_cache:
            return cls._visual_model_cache[path_key]

        if not model_path.exists():
            raise FileNotFoundError(f"Visual-context model not found: {model_path}")

        model = VisualContextModel.load(path_key)
        model.eval()

        cls._visual_model_cache[path_key] = model
        return model

    @classmethod
    def _load_combined_model(cls, model_path):
        """Load and cache the combined compatibility classifier."""
        path_key = str(model_path)

        if path_key in cls._combined_model_cache:
            return cls._combined_model_cache[path_key]

        if not model_path.exists():
            raise FileNotFoundError(f"Combined classifier not found: {model_path}")

        model = CombinedEdgeClassifier.load(path_key)
        model.eval()

        cls._combined_model_cache[path_key] = model
        return model

    def _compute_combined_probabilities(self):
        """
        Compute one combined compatibility probability per candidate.

        Piece embeddings are calculated once per puzzle reset. The same
        embeddings and global context are then reused for all 66 pairs.
        """
        if not self.current_candidates:
            self.combined_probabilities = np.array(
                [],
                dtype=np.float32,
            )
            return

        pieces = sorted(
            self.generator.pieces,
            key=lambda piece: piece.piece_id,
        )

        piece_tensors = [
            preprocess_piece(
                piece.piece_image_path,
                piece.mask_path,
            )
            for piece in pieces
        ]

        batch = torch.stack(piece_tensors)

        with torch.no_grad():
            embeddings = self.visual_model.encode_pieces(batch)
            z_global = self.visual_model.compute_global_context(embeddings)

        embedding_by_id = {
            piece.piece_id: embeddings[index] for index, piece in enumerate(pieces)
        }

        probabilities = []

        for candidate in self.current_candidates:
            piece_a = candidate.piece_a
            piece_b = candidate.piece_b

            visual_probability = self.visual_model.predict_single(
                embedding_by_id[piece_a],
                embedding_by_id[piece_b],
                z_global,
            )

            combined_features = candidate_feature_vector(
                candidate,
                visual_probability,
            )

            combined_probability = self.combined_model.predict_proba_single(
                combined_features
            )

            probabilities.append(combined_probability)

        self.combined_probabilities = np.asarray(
            probabilities,
            dtype=np.float32,
        )

        if len(self.combined_probabilities) != len(self.current_candidates):
            raise RuntimeError(
                "Combined probability count does not match the number of candidates."
            )

    def reset(self):
        """Reset the puzzle and sort candidates by combined probability."""
        self.graph.reset()

        self.step_count = 0
        self.wrong_budget = 12
        self.wrong_count = 0

        self.current_candidates = self.generator.generate_candidates()

        self._compute_combined_probabilities()

        # Experiment 2:
        # Sort candidates from highest to lowest combined probability.
        order = np.argsort(-self.combined_probabilities)

        self.current_candidates = [self.current_candidates[index] for index in order]

        self.combined_probabilities = self.combined_probabilities[order]

        return self._get_obs()

    def _candidate_features(self):
        """
        Build the candidate portion of the PPO observation.

        There are 13 features for every candidate.
        """
        features = []

        for index, candidate in enumerate(self.current_candidates):
            valid = 1.0 if self.graph.is_physically_valid(candidate) else 0.0

            degree_a = self.graph.degree(candidate.piece_a) / max(
                self.num_pieces - 1, 1
            )

            degree_b = self.graph.degree(candidate.piece_b) / max(
                self.num_pieces - 1, 1
            )

            same_component = (
                1.0
                if self.graph.same_component(
                    candidate.piece_a,
                    candidate.piece_b,
                )
                else 0.0
            )

            wrong_ratio = self.wrong_count / max(self.wrong_budget, 1)

            combined_probability = float(self.combined_probabilities[index])

            features.extend(
                [
                    # Non-privileged handcrafted compatibility score.
                    float(candidate.final_score),
                    # Combined handcrafted + ResNet compatibility.
                    combined_probability,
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
        """Return graph and candidate features as one flat observation."""
        graph_features = list(self.graph.graph_features())
        candidate_features = self._candidate_features()

        return np.asarray(
            graph_features + candidate_features,
            dtype=np.float32,
        )

    def get_action_mask(self):
        """Return a Boolean mask of currently valid candidate actions."""
        return np.asarray(
            [
                self.graph.is_physically_valid(candidate)
                for candidate in self.current_candidates
            ],
            dtype=bool,
        )

    def _is_true_candidate(self, candidate):
        """Check candidate correctness using training ground truth."""
        return self.generator.is_true_pair(
            candidate.piece_a,
            candidate.piece_b,
        )

    def _count_correct_edges(self):
        """Count currently accepted edges that are true neighbours."""
        correct = 0

        for edge in self.graph.edges:
            if self.generator.is_true_pair(
                edge.piece_a,
                edge.piece_b,
            ):
                correct += 1

        return correct

    def step(self, action):
        """Apply one candidate-selection action."""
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

        combined_probability = float(self.combined_probabilities[action])

        info["candidate_id"] = candidate.candidate_id
        info["piece_a"] = candidate.piece_a
        info["piece_b"] = candidate.piece_b
        info["valid"] = valid
        info["is_true"] = is_true
        info["score"] = float(candidate.final_score)
        info["combined_probability"] = combined_probability
        info["uncertainty"] = float(candidate.uncertainty)

        if not valid:
            self.wrong_count += 1
            reward = -3.0
            self.graph.reject_candidate(candidate)

        elif is_true:
            # The reward uses the non-privileged no-bbox score.
            reward = 1.0 + float(candidate.final_score)

            self.graph.add_tentative_edge(candidate)
            self.graph.confirm_high_confidence_edges(threshold=0.85)

        else:
            self.wrong_count += 1

            reward = -1.0 - (0.35 * self.wrong_count)

            self.graph.reject_candidate(candidate)

        correct_edges = self._count_correct_edges()
        total_true_edges = len(self.true_edges)

        info["correct_edges"] = correct_edges
        info["total_true_edges"] = total_true_edges

        if correct_edges == total_true_edges:
            efficiency_bonus = (
                max(
                    0,
                    self.wrong_budget - self.wrong_count,
                )
                * 0.5
            )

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
