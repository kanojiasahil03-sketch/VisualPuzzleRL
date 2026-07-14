"""
Learned Edge Classifier for VisualPuzzleRL Stage 6.

Trains a small neural network to predict:
candidate features -> P(true edge)

Used by:
    scripts/train_edge_classifier.py
    scripts/evaluate_edge_classifier.py
"""

import torch
import torch.nn as nn
import numpy as np


# Raw feature names in extraction order.
# These names must match CandidateConnection attributes from graph_memory.py.
FEATURE_SPEC = [
    ("boundary_score", ["boundary_score", "boundary_colour_sim", "boundary_sim"]),
    ("colour_score", ["colour_score", "colour_sim", "color_score", "color_sim"]),
    ("texture_score", ["texture_score", "texture_sim"]),
    ("context_score", ["context_score"]),
    ("geometry_score", ["geometry_score", "geo_score"]),
    ("uncertainty", ["uncertainty"]),
]

NUM_RAW_FEATURES = len(FEATURE_SPEC)


def _get_attr_safe(obj, names, default=0.0):
    """
    Try multiple attribute names on a CandidateConnection object or dict.
    """
    for name in names:
        if hasattr(obj, name):
            val = getattr(obj, name)
            if val is not None:
                return float(val)

        if isinstance(obj, dict) and name in obj:
            val = obj[name]
            if val is not None:
                return float(val)

    return float(default)


def extract_candidate_features(candidate) -> np.ndarray:
    """
    Extract raw features from one CandidateConnection.

    Returns:
        np.ndarray shape: (NUM_RAW_FEATURES,)
    """
    features = []

    for _, attr_names in FEATURE_SPEC:
        features.append(_get_attr_safe(candidate, attr_names))

    return np.array(features, dtype=np.float32)


def extract_batch_features(candidates) -> np.ndarray:
    """
    Extract features from many candidates.

    Returns:
        np.ndarray shape: (N, NUM_RAW_FEATURES)
    """
    return np.array(
        [extract_candidate_features(candidate) for candidate in candidates],
        dtype=np.float32,
    )


class EdgeClassifier(nn.Module):
    """
    MLP binary classifier.

    Input:
        candidate raw features

    Output:
        raw logit

    Probability:
        sigmoid(logit)
    """

    def __init__(self, input_dim=NUM_RAW_FEATURES, hidden_dims=(64, 32), dropout=0.2):
        super().__init__()

        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, 1))

        self.net = nn.Sequential(*layers)
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Raw logit output.
        Shape: (batch,)
        """
        return self.net(x).squeeze(-1)

    def predict_proba_batch(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict probabilities for torch tensor batch.
        """
        self.eval()

        with torch.no_grad():
            logits = self.forward(x)
            probs = torch.sigmoid(logits)

        return probs

    def predict_proba_single(self, features: np.ndarray) -> float:
        """
        Predict probability for one candidate.
        """
        self.eval()

        x = torch.tensor(features, dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            prob = torch.sigmoid(self.forward(x)).item()

        return float(prob)

    def predict_proba_numpy(self, features: np.ndarray) -> np.ndarray:
        """
        Predict probabilities for numpy array.

        Input:
            features shape: (N, input_dim)

        Output:
            probs shape: (N,)
        """
        self.eval()

        x = torch.tensor(features, dtype=torch.float32)

        with torch.no_grad():
            probs = torch.sigmoid(self.forward(x)).cpu().numpy()

        return probs

    def save(self, path: str):
        """
        Save model weights and config.
        """
        torch.save(
            {
                "state_dict": self.state_dict(),
                "input_dim": self.input_dim,
                "hidden_dims": self.hidden_dims,
                "dropout": self.dropout,
            },
            path,
        )

        print(f"Model saved to {path}")

    @classmethod
    def load(cls, path: str) -> "EdgeClassifier":
        """
        Load model safely across different PyTorch versions.
        """
        try:
            checkpoint = torch.load(
                path,
                map_location="cpu",
                weights_only=True,
            )
        except TypeError:
            checkpoint = torch.load(
                path,
                map_location="cpu",
            )

        input_dim = checkpoint.get("input_dim", NUM_RAW_FEATURES)
        hidden_dims = checkpoint.get("hidden_dims", (64, 32))
        dropout = checkpoint.get("dropout", 0.2)

        model = cls(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            dropout=dropout,
        )

        model.load_state_dict(checkpoint["state_dict"])
        model.eval()

        print(f"Model loaded from {path}")

        return model