"""
Edge Encoder for Stage 5 Relational RL.

V1: MLP placeholder operating on synthetic embeddings.
V2 (future): CNN that processes actual edge-strip pixels from piece images.

The edge encoder produces per-side embeddings so the RL agent
can assess edge compatibility between candidate and anchor pieces.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgeEncoderMLP(nn.Module):
    """
    Simple MLP edge encoder for Stage 5 v1.
    Takes raw edge features and projects to a learned embedding space.

    In the synthetic pipeline, edge features are already informative
    (matching edges have high cosine sim). This module learns to refine them.
    """

    def __init__(self, input_dim: int = 16, hidden_dim: int = 64, output_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, edge_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            edge_features: (batch, 4, input_dim) — four edges per piece
        Returns:
            (batch, 4, output_dim) — refined edge embeddings
        """
        B, S, D = edge_features.shape
        flat = edge_features.reshape(B * S, D)
        out = self.net(flat)
        return out.reshape(B, S, -1)


class EdgeEncoderCNN(nn.Module):
    """
    CNN edge encoder for Stage 5 v2 — processes actual pixel strips.

    Each edge strip is extracted as an 8×64 pixel image (height × width along edge).
    Encodes it to a fixed-size embedding for compatibility scoring.

    Usage (future):
        strip = extract_edge_strip(piece_image, side='right', strip_width=8)
        embedding = encoder(strip)  # (batch, output_dim)
    """

    def __init__(self, strip_height: int = 8, strip_width: int = 64, output_dim: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 16)),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.fc = nn.Linear(32, output_dim)

    def forward(self, strips: torch.Tensor) -> torch.Tensor:
        """
        Args:
            strips: (batch, 3, H, W) — RGB edge strips
        Returns:
            (batch, output_dim)
        """
        x = self.conv(strips)
        x = x.squeeze(-1).squeeze(-1)
        return self.fc(x)


def edge_cosine_similarity(
    edge_a: torch.Tensor, edge_b: torch.Tensor
) -> torch.Tensor:
    """
    Compute cosine similarity between two edge embeddings.
    Args:
        edge_a: (batch, dim)
        edge_b: (batch, dim)
    Returns:
        (batch,) cosine similarities
    """
    return F.cosine_similarity(edge_a, edge_b, dim=-1)
