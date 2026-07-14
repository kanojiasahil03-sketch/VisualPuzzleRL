"""
Visual Context Compatibility Model for VisualPuzzleRL.

Architecture:
    piece image (224×224, mask-aware preprocessing)
        ↓ frozen pretrained ResNet18
    piece embedding z (512-d)
        ↓ mean pool all pieces
    global context z_global (512-d)

    Candidate pair A–B:
    [z_a, z_b, |z_a-z_b|, z_a*z_b, z_global]  →  2560-d
        ↓ MLP(256 → 64 → 1)
        ↓ sigmoid
    P(true neighbour)

Key design decisions:
    - ResNet18 is FROZEN. Only the MLP head is trained.
    - Piece images are preprocessed with mask awareness:
      outside-mask pixels filled with ImageNet mean colour,
      padded to square, resized to 224×224, ImageNet-normalised.
    - Global context = mean of all piece embeddings in the puzzle.
    - No bbox coordinates, no piece IDs, no spatial metadata in input.

Usage:
    from visual_context_model import VisualContextModel, preprocess_piece

    model = VisualContextModel.load("models/visual_context_model.pt")
    prob = model.predict_pair(z_a, z_b, z_global)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as T
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Optional, Union, List


# ── Preprocessing ─────────────────────────────────────────────────────

# ImageNet mean colour (RGB, 0-255) used to fill outside-mask regions
IMAGENET_MEAN_RGB = (0.485 * 255, 0.456 * 255, 0.406 * 255)

# Standard ImageNet normalisation for torchvision models
IMAGENET_NORMALIZE = T.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
)

INPUT_SIZE = 224  # ResNet18 expected input


def preprocess_piece(
    piece_path: str,
    mask_path: Optional[str] = None,
    input_size: int = INPUT_SIZE,
) -> torch.Tensor:
    """
    Load and preprocess a single puzzle piece for ResNet18.

    Steps:
        1. Load piece image (RGB)
        2. Load mask if available
        3. Fill outside-mask pixels with ImageNet mean colour
        4. Pad to square preserving aspect ratio
        5. Resize to input_size × input_size
        6. Convert to tensor and apply ImageNet normalisation

    Args:
        piece_path: path to piece PNG image
        mask_path:  path to binary mask (BMP or PNG), optional
        input_size: target size (default 224)

    Returns:
        torch.Tensor of shape (3, input_size, input_size)
    """
    # Load piece image
    img = Image.open(piece_path).convert("RGB")
    img_np = np.array(img, dtype=np.float32)

    # Load and apply mask if available
    if mask_path and Path(mask_path).exists():
        mask = Image.open(mask_path).convert("L")
        mask = mask.resize(img.size, Image.NEAREST)
        mask_np = np.array(mask, dtype=np.float32) / 255.0

        # Fill outside-mask pixels with ImageNet mean
        for c in range(3):
            img_np[:, :, c] = (
                img_np[:, :, c] * mask_np
                + IMAGENET_MEAN_RGB[c] * (1.0 - mask_np)
            )
    else:
        # If piece has alpha channel, use it as mask
        img_rgba = Image.open(piece_path)
        if img_rgba.mode == "RGBA":
            alpha = np.array(img_rgba.split()[-1], dtype=np.float32) / 255.0
            for c in range(3):
                img_np[:, :, c] = (
                    img_np[:, :, c] * alpha
                    + IMAGENET_MEAN_RGB[c] * (1.0 - alpha)
                )

    # Convert back to PIL for transforms
    img_filled = Image.fromarray(img_np.astype(np.uint8))

    # Pad to square
    w, h = img_filled.size
    max_dim = max(w, h)
    padded = Image.new("RGB",
                       (max_dim, max_dim),
                       tuple(int(c) for c in IMAGENET_MEAN_RGB))
    offset_x = (max_dim - w) // 2
    offset_y = (max_dim - h) // 2
    padded.paste(img_filled, (offset_x, offset_y))

    # Resize and convert to tensor
    transform = T.Compose([
        T.Resize((input_size, input_size)),
        T.ToTensor(),           # (3, H, W), values in [0, 1]
        IMAGENET_NORMALIZE,
    ])

    return transform(padded)


def preprocess_pieces_batch(
    piece_paths: List[str],
    mask_paths: Optional[List[str]] = None,
    input_size: int = INPUT_SIZE,
) -> torch.Tensor:
    """
    Preprocess multiple pieces into a batch tensor.

    Returns:
        torch.Tensor of shape (N, 3, input_size, input_size)
    """
    tensors = []
    for i, pp in enumerate(piece_paths):
        mp = mask_paths[i] if mask_paths and i < len(mask_paths) else None
        tensors.append(preprocess_piece(pp, mp, input_size))
    return torch.stack(tensors)


# ── Encoder ───────────────────────────────────────────────────────────

class PieceEncoder(nn.Module):
    """
    Frozen ResNet18 that produces 512-d embeddings from piece images.
    All parameters are frozen — no gradients, no fine-tuning.
    """

    def __init__(self):
        super().__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        # Remove final classification layer
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        # Freeze everything
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.embed_dim = 512

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, 3, 224, 224)
        Returns:
            (batch, 512) L2-normalised embeddings
        """
        with torch.no_grad():
            feat = self.backbone(x)          # (batch, 512, 1, 1)
            feat = feat.squeeze(-1).squeeze(-1)  # (batch, 512)
            feat = F.normalize(feat, dim=-1)
        return feat


# ── Compatibility Head ────────────────────────────────────────────────

class CompatibilityHead(nn.Module):
    """
    MLP that predicts P(true edge) from pairwise + global features.

    Input: [z_a, z_b, |z_a-z_b|, z_a*z_b, z_global] = 2560-d
    Output: logit (apply sigmoid for probability)
    """

    def __init__(self, input_dim: int = 2560, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# ── Full Model ────────────────────────────────────────────────────────

class VisualContextModel(nn.Module):
    """
    Complete visual context compatibility model.

    Combines:
        - Frozen ResNet18 piece encoder
        - Mean-pooled global context
        - Trainable pairwise compatibility MLP

    Only the compatibility head is trained.
    """

    def __init__(self):
        super().__init__()
        self.encoder = PieceEncoder()
        self.head = CompatibilityHead(input_dim=5 * self.encoder.embed_dim)
        self.embed_dim = self.encoder.embed_dim

    def encode_pieces(self, piece_images: torch.Tensor) -> torch.Tensor:
        """
        Encode a batch of piece images to embeddings.

        Args:
            piece_images: (N, 3, 224, 224)
        Returns:
            (N, 512) embeddings
        """
        return self.encoder(piece_images)

    def compute_global_context(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Compute global puzzle context via mean pooling.

        Args:
            embeddings: (N, 512) all piece embeddings
        Returns:
            (512,) global context vector
        """
        return embeddings.mean(dim=0)

    def build_pair_features(
        self,
        z_a: torch.Tensor,
        z_b: torch.Tensor,
        z_global: torch.Tensor,
    ) -> torch.Tensor:
        """
        Build the 2560-d pair representation.

        Args:
            z_a: (batch, 512) or (512,)
            z_b: (batch, 512) or (512,)
            z_global: (512,) — same for all pairs in one puzzle

        Returns:
            (batch, 2560) pair features
        """
        if z_a.dim() == 1:
            z_a = z_a.unsqueeze(0)
        if z_b.dim() == 1:
            z_b = z_b.unsqueeze(0)

        batch_size = z_a.shape[0]
        z_g = z_global.unsqueeze(0).expand(batch_size, -1)

        pair = torch.cat([
            z_a,
            z_b,
            (z_a - z_b).abs(),
            z_a * z_b,
            z_g,
        ], dim=-1)

        return pair

    def forward(
        self,
        z_a: torch.Tensor,
        z_b: torch.Tensor,
        z_global: torch.Tensor,
    ) -> torch.Tensor:
        """
        Predict compatibility logit for candidate pairs.

        Args:
            z_a: (batch, 512)
            z_b: (batch, 512)
            z_global: (512,)
        Returns:
            (batch,) logits
        """
        pair_feat = self.build_pair_features(z_a, z_b, z_global)
        return self.head(pair_feat)

    def predict_proba(
        self,
        z_a: torch.Tensor,
        z_b: torch.Tensor,
        z_global: torch.Tensor,
    ) -> torch.Tensor:
        """Calibrated probabilities."""
        self.eval()
        with torch.no_grad():
            logits = self.forward(z_a, z_b, z_global)
            return torch.sigmoid(logits)

    def predict_single(
        self,
        z_a: torch.Tensor,
        z_b: torch.Tensor,
        z_global: torch.Tensor,
    ) -> float:
        """Probability for a single pair."""
        return self.predict_proba(z_a, z_b, z_global).item()

    def save(self, path: str):
        """Save only the trainable head + config."""
        torch.save({
            "head_state_dict": self.head.state_dict(),
            "embed_dim": self.embed_dim,
        }, path)
        print(f"Visual context model saved to {path}")

    @classmethod
    def load(cls, path: str) -> "VisualContextModel":
        """Load model (rebuilds frozen encoder, loads trained head)."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = cls()
        model.head.load_state_dict(checkpoint["head_state_dict"])
        model.eval()
        print(f"Visual context model loaded from {path}")
        return model
