"""
encoders/reference_encoder.py

Reference Encoder — CNN that encodes the full reference image
into a structural latent space.

IMPORTANT: This encoder is used ONLY during training
to supervise the piece encoder via contrastive alignment.
The RL agent NEVER sees the reference image or its embeddings.

Input:  reference image (3 x 256 x 256) normalised to [0,1]
Output: structural embedding (256-dim)
        + spatial feature map (128 x 32 x 32) for local supervision
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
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


class ReferenceEncoder(nn.Module):
    """
    CNN encoder for the full reference image.

    Learns a structural latent space that captures:
      - global spatial layout
      - colour region structure
      - texture distribution

    This defines the TARGET space that the piece encoder
    learns to align with during contrastive training.

    Input:  (B, 3, 256, 256) float32 in [0, 1]
    Output: (B, 256) normalised global embedding
            (B, 128, 32, 32) spatial feature map
    """

    def __init__(self, embed_dim=256):
        super().__init__()
        self.embed_dim = embed_dim

        self.backbone = nn.Sequential(
            # 256x256 → 128x128
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),

            # 128x128 → 64x64
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),

            # 64x64 → 32x32
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.ReLU(inplace=True),
        )

        self.res_blocks = nn.Sequential(
            ResBlock(128),
            ResBlock(128),
            ResBlock(128),
        )

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.projector = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, embed_dim),
        )

    def forward(self, x):
        """
        x: (B, 3, 256, 256) float32 in [0, 1]
        returns:
            global_emb:  (B, embed_dim) L2-normalised
            spatial_map: (B, 128, 32, 32) for local patch supervision
        """
        feat        = self.backbone(x)       # (B, 128, 32, 32)
        feat        = self.res_blocks(feat)  # (B, 128, 32, 32)
        spatial_map = feat                   # keep for local supervision
        pooled      = self.pool(feat)        # (B, 128, 1, 1)
        pooled      = pooled.flatten(1)      # (B, 128)
        global_emb  = self.projector(pooled) # (B, embed_dim)
        return F.normalize(global_emb, dim=-1), spatial_map

    def get_patch_embedding(self, x, gx, gy, grid_size=8):
        """
        Get embedding for a specific grid patch in the reference.
        Used during contrastive training for local alignment.

        gx, gy: grid coordinates (0 to grid_size-1)
        """
        _, spatial_map = self.forward(x)
        B, C, H, W = spatial_map.shape
        ph = H // grid_size
        pw = W // grid_size
        patch = spatial_map[
            :, :,
            gy*ph:(gy+1)*ph,
            gx*pw:(gx+1)*pw
        ]
        pooled = patch.mean(dim=[2,3])        # (B, 128)
        # Project to embed_dim to match piece encoder output
        if not hasattr(self, "_patch_proj"):
            self._patch_proj = nn.Linear(128, self.embed_dim).to(pooled.device)
        pooled = self._patch_proj(pooled)      # (B, embed_dim)
        return F.normalize(pooled, dim=-1)
