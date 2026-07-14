from __future__ import annotations
from pathlib import Path
from typing import Iterable
import numpy as np
import torch
import torch.nn as nn

FEATURE_NAMES = (
    "boundary_score", "colour_score", "texture_score",
    "context_score", "geometry_score", "uncertainty",
    "visual_probability",
)

class CombinedEdgeClassifier(nn.Module):
    def __init__(self, input_dim: int = len(FEATURE_NAMES), dropout: float = 0.15):
        super().__init__()
        self.input_dim = input_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(32, 16), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            return torch.sigmoid(self.forward(x))

    def predict_proba_single(self, features: Iterable[float]) -> float:
        x = torch.tensor(list(features), dtype=torch.float32).unsqueeze(0)
        return float(self.predict_proba(x).item())

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": self.state_dict(),
            "input_dim": self.input_dim,
            "feature_names": FEATURE_NAMES,
        }, path)
        print(f"Combined classifier saved to {path}")

    @classmethod
    def load(cls, path: str | Path) -> "CombinedEdgeClassifier":
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(input_dim=int(ckpt.get("input_dim", len(FEATURE_NAMES))))
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        print(f"Combined classifier loaded from {path}")
        return model

def candidate_feature_vector(candidate, visual_probability: float) -> np.ndarray:
    return np.asarray([
        float(candidate.boundary_score),
        float(candidate.colour_score),
        float(candidate.texture_score),
        float(candidate.context_score),
        float(candidate.geometry_score),
        float(candidate.uncertainty),
        float(visual_probability),
    ], dtype=np.float32)
