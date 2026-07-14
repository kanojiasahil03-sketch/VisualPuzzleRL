"""
networks/cnn_encoder.py

Shared CNN backbone used by all three PPO agents.
Learns its own feature detectors from raw pixels + reward signal.
No hand-crafted features. No OpenCV. No Sobel. No ORB.
Pure PyTorch convolutional layers trained end-to-end via PPO.
"""

import torch
import torch.nn as nn


class CNNEncoder(nn.Module):
    """
    Small CNN encoder. Shared architecture across all three agents.

    Takes raw pixel image (B, C, H, W) normalised to [0,1].
    Returns spatial feature map (B, out_channels, H/8, W/8).

    With 64x64 input  → output is (B, out_channels, 8, 8)
    With 128x128 input → output is (B, out_channels, 16, 16)

    The network learns:
      - edges (discovered, not hand-crafted)
      - textures
      - shapes
      - colour patterns
    All purely from the reward signal via backprop through PPO.
    """

    def __init__(self, in_channels=3, out_channels=64):
        super().__init__()
        self.out_channels = out_channels
        self.encoder = nn.Sequential(
            # Layer 1: low-level features (edges, colours)
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.LayerNorm([32, 1, 1]),  # placeholder, set properly in forward
            nn.ReLU(inplace=True),

            # Layer 2: mid-level features (textures, corners)
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),

            # Layer 3: high-level features (object parts, patterns)
            nn.Conv2d(64, out_channels, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )

        # Use GroupNorm instead of LayerNorm — works with variable spatial sizes
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, out_channels, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        """
        x: (B, C, H, W) float tensor normalised to [0, 1]
        returns: (B, out_channels, H/8, W/8) feature map
        """
        return self.encoder(x)

    def get_output_size(self, input_h, input_w):
        """Compute output spatial size for given input size."""
        return input_h // 8, input_w // 8


class SharedBackbone(nn.Module):
    """
    Single CNN backbone with shared weights.
    Used when you want the same encoder for piece, reference, reconstruction.
    Sharing weights encourages learning a common representation
    that works across all three image types.
    """

    def __init__(self, in_channels=3, out_channels=64):
        super().__init__()
        self.encoder = CNNEncoder(in_channels, out_channels)

    def forward(self, *images):
        """
        Encode multiple images with shared weights.
        Each image: (B, C, H, W)
        Returns: tuple of feature maps, one per input image
        """
        return tuple(self.encoder(img) for img in images)
