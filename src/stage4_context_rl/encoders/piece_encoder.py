"""
encoders/piece_encoder.py

Piece Encoder — CNN that learns visual features from raw piece pixels.
Trained with contrastive alignment against reference encoder.
After training, used by RL agent as perception layer.

Input:  piece image (3 x 64 x 64) normalised to [0,1]
Output: embedding vector (256-dim)

Learns:
  - shape features (edge profiles, concavity/convexity)
  - colour features (dominant colour, gradient direction)
  - texture features (fine-grained patterns)

Does NOT learn:
  - placement decisions (that is RL)
  - ordering decisions (that is RL)
  - any heuristic rules
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    """Small residual block for stable deep feature learning."""
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(x + self.net(x))


class PieceEncoder(nn.Module):
    """
    CNN encoder for individual puzzle pieces.

    Architecture:
      3 strided conv layers (downsampling)
      2 residual blocks (feature refinement)
      Global average pooling
      FC projection → 256-dim embedding

    Input:  (B, 3, 64, 64) float32 in [0, 1]
    Output: (B, 256) normalised embedding
    """

    def __init__(self, embed_dim=256):
        super().__init__()
        self.embed_dim = embed_dim

        self.backbone = nn.Sequential(
            # Stage 1: 64x64 → 32x32, 3→32 channels
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),

            # Stage 2: 32x32 → 16x16, 32→64 channels
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),

            # Stage 3: 16x16 → 8x8, 64→128 channels
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.ReLU(inplace=True),
        )

        # Residual blocks for deeper feature extraction
        self.res_blocks = nn.Sequential(
            ResBlock(128),
            ResBlock(128),
        )

        # Global average pooling → 128-dim
        self.pool = nn.AdaptiveAvgPool2d(1)

        # Project to embedding dimension
        self.projector = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, embed_dim),
        )

    def forward(self, x):
        """
        x: (B, 3, 64, 64) float32 in [0, 1]
        returns: (B, embed_dim) L2-normalised embedding
        """
        feat = self.backbone(x)       # (B, 128, 8, 8)
        feat = self.res_blocks(feat)  # (B, 128, 8, 8)
        feat = self.pool(feat)        # (B, 128, 1, 1)
        feat = feat.flatten(1)        # (B, 128)
        emb  = self.projector(feat)   # (B, embed_dim)
        return F.normalize(emb, dim=-1)  # L2 normalise

    def get_spatial_features(self, x):
        """
        Return spatial feature map (before pooling).
        Used by graph environment for edge compatibility scoring.
        Output: (B, 128, 8, 8)
        """
        feat = self.backbone(x)
        return self.res_blocks(feat)
