"""
Stage 7 visual-context model.

Pipeline:
    RGBA/RGB puzzle pieces
        -> CustomPieceCNN
        -> piece embeddings
        -> GlobalContextModel
        -> contextualised embeddings + global puzzle reference
        -> CompatibilityHead
        -> pairwise adjacency logits

No pretrained model is used.
No bbox, coordinates, piece IDs, or original reference image are used.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ContextModelOutput:
    """Outputs produced for one batch of puzzle sets."""

    piece_embeddings: torch.Tensor
    contextual_embeddings: torch.Tensor
    global_reference: torch.Tensor
    adjacency_logits: torch.Tensor


class CustomPieceCNN(nn.Module):
    """
    Trainable CNN that processes each complete puzzle piece.

    Input:
        (B, N, 4, H, W) or (B*N, 4, H, W)

    Output:
        spatial feature map: (..., 256, 8, 8) for 128x128 input
        piece embedding:     (..., 256)
    """

    def __init__(self, input_channels: int = 4, embedding_dim: int = 256):
        super().__init__()

        self.embedding_dim = embedding_dim

        self.features = nn.Sequential(
            self._block(input_channels, 32),
            nn.MaxPool2d(2),  # 128 -> 64

            self._block(32, 64),
            nn.MaxPool2d(2),  # 64 -> 32

            self._block(64, 128),
            nn.MaxPool2d(2),  # 32 -> 16

            self._block(128, 256),
            nn.MaxPool2d(2),  # 16 -> 8
        )

        self.embedding_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )

    @staticmethod
    def _block(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(
        self,
        images: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            images:
                (M, 4, H, W)

        Returns:
            spatial_features:
                (M, 256, H/16, W/16)

            embeddings:
                (M, embedding_dim), L2-normalised
        """
        spatial_features = self.features(images)
        embeddings = self.embedding_head(spatial_features)
        embeddings = F.normalize(embeddings, dim=-1)

        return spatial_features, embeddings


class GlobalContextModel(nn.Module):
    """
    Learns relationships among all pieces belonging to one puzzle.

    The input order does not represent puzzle position.
    Self-attention is permutation equivariant when no positional
    encoding is added.
    """

    def __init__(
        self,
        embedding_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 2,
        feedforward_dim: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        self.global_projection = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.GELU(),
            nn.LayerNorm(embedding_dim),
        )

    def forward(
        self,
        piece_embeddings: torch.Tensor,
        valid_piece_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            piece_embeddings:
                (B, N, D)

            valid_piece_mask:
                (B, N), True for real pieces and False for padding.

        Returns:
            contextual_embeddings:
                (B, N, D)

            global_reference:
                (B, D)
        """
        padding_mask = None

        if valid_piece_mask is not None:
            if valid_piece_mask.dtype != torch.bool:
                valid_piece_mask = valid_piece_mask.bool()

            # Transformer expects True where positions should be ignored.
            padding_mask = ~valid_piece_mask

        contextual = self.encoder(
            piece_embeddings,
            src_key_padding_mask=padding_mask,
        )

        if valid_piece_mask is None:
            global_reference = contextual.mean(dim=1)
        else:
            weights = valid_piece_mask.unsqueeze(-1).to(contextual.dtype)
            summed = (contextual * weights).sum(dim=1)
            count = weights.sum(dim=1).clamp_min(1.0)
            global_reference = summed / count

        global_reference = self.global_projection(global_reference)
        global_reference = F.normalize(global_reference, dim=-1)

        return contextual, global_reference


class CompatibilityHead(nn.Module):
    """
    Predicts whether Piece i and Piece j are direct neighbours.

    Symmetric pair features are used so:

        score(i, j) == score(j, i)

    Inputs:
        z_i + z_j
        |z_i - z_j|
        z_i * z_j
        global reference

    Total input:
        4 * embedding_dim
    """

    def __init__(
        self,
        embedding_dim: int = 256,
        dropout: float = 0.2,
    ):
        super().__init__()

        input_dim = 4 * embedding_dim

        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),

            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(dropout),

            nn.Linear(64, 1),
        )

    def forward(
        self,
        piece_a: torch.Tensor,
        piece_b: torch.Tensor,
        global_reference: torch.Tensor,
    ) -> torch.Tensor:
        pair_features = torch.cat(
            [
                piece_a + piece_b,
                torch.abs(piece_a - piece_b),
                piece_a * piece_b,
                global_reference,
            ],
            dim=-1,
        )

        return self.network(pair_features).squeeze(-1)


class FullContextModel(nn.Module):
    """
    Complete Stage 7 perception model.

    Input:
        pieces: (B, N, 4, H, W)

    Output:
        full symmetric adjacency-logit matrix: (B, N, N)
    """

    def __init__(
        self,
        input_channels: int = 4,
        embedding_dim: int = 256,
    ):
        super().__init__()

        self.embedding_dim = embedding_dim

        self.piece_encoder = CustomPieceCNN(
            input_channels=input_channels,
            embedding_dim=embedding_dim,
        )

        self.context_model = GlobalContextModel(
            embedding_dim=embedding_dim,
        )

        self.compatibility_head = CompatibilityHead(
            embedding_dim=embedding_dim,
        )

    def encode_puzzles(
        self,
        pieces: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Encode all pieces while keeping puzzle grouping.

        Args:
            pieces:
                (B, N, C, H, W)

        Returns:
            spatial_features:
                (B, N, 256, H/16, W/16)

            piece_embeddings:
                (B, N, D)
        """
        if pieces.ndim != 5:
            raise ValueError(
                f"Expected pieces shape (B,N,C,H,W), got {pieces.shape}"
            )

        batch_size, num_pieces, channels, height, width = pieces.shape

        flat_pieces = pieces.reshape(
            batch_size * num_pieces,
            channels,
            height,
            width,
        )

        flat_spatial, flat_embeddings = self.piece_encoder(flat_pieces)

        spatial_features = flat_spatial.reshape(
            batch_size,
            num_pieces,
            *flat_spatial.shape[1:],
        )

        piece_embeddings = flat_embeddings.reshape(
            batch_size,
            num_pieces,
            self.embedding_dim,
        )

        return spatial_features, piece_embeddings

    def predict_adjacency_logits(
        self,
        contextual_embeddings: torch.Tensor,
        global_reference: torch.Tensor,
        valid_piece_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Predict all pairwise adjacency logits.

        Returns:
            logits with shape (B, N, N)
        """
        batch_size, num_pieces, _ = contextual_embeddings.shape

        piece_i = contextual_embeddings.unsqueeze(2).expand(
            -1,
            -1,
            num_pieces,
            -1,
        )

        piece_j = contextual_embeddings.unsqueeze(1).expand(
            -1,
            num_pieces,
            -1,
            -1,
        )

        global_pairs = global_reference[:, None, None, :].expand(
            -1,
            num_pieces,
            num_pieces,
            -1,
        )

        logits = self.compatibility_head(
            piece_i,
            piece_j,
            global_pairs,
        )

        # A piece cannot be adjacent to itself.
        diagonal_mask = torch.eye(
            num_pieces,
            dtype=torch.bool,
            device=logits.device,
        ).unsqueeze(0)

        logits = logits.masked_fill(diagonal_mask, -1e9)

        if valid_piece_mask is not None:
            pair_mask = (
                valid_piece_mask.unsqueeze(2)
                & valid_piece_mask.unsqueeze(1)
            )
            logits = logits.masked_fill(~pair_mask, -1e9)

        return logits

    def forward(
        self,
        pieces: torch.Tensor,
        valid_piece_mask: torch.Tensor | None = None,
    ) -> ContextModelOutput:
        _, piece_embeddings = self.encode_puzzles(pieces)

        contextual_embeddings, global_reference = self.context_model(
            piece_embeddings,
            valid_piece_mask=valid_piece_mask,
        )

        adjacency_logits = self.predict_adjacency_logits(
            contextual_embeddings,
            global_reference,
            valid_piece_mask=valid_piece_mask,
        )

        return ContextModelOutput(
            piece_embeddings=piece_embeddings,
            contextual_embeddings=contextual_embeddings,
            global_reference=global_reference,
            adjacency_logits=adjacency_logits,
        )
