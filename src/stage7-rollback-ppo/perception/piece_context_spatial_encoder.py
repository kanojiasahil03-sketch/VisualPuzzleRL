"""
Stage 7 spatial visual-context model.

Pipeline:
    RGBA puzzle pieces
        -> shared CustomPieceCNN
        -> spatial feature maps + pooled piece embeddings

    pooled embeddings
        -> permutation-equivariant global Transformer
        -> contextual piece embeddings

    spatial map A + spatial map B
        -> learned projection
        -> local cross-correlation
        -> symmetric spatial interaction vector

    contextual pair features + spatial interaction
        -> symmetric compatibility head
        -> adjacency logits

No pretrained model is used.
No bbox, coordinates, original image, piece IDs or true adjacency
are used during inference.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from piece_context_encoder import (
    ContextModelOutput,
    CustomPieceCNN,
    GlobalContextModel,
)


class SymmetricSpatialInteraction(nn.Module):
    """
    Compare local feature regions from every pair of pieces.

    Input:
        spatial_features: (B, N, 256, H, W)

    Output:
        pair interaction vectors: (B, N, N, output_dim)

    The resulting representation is symmetric:

        interaction(i, j) == interaction(j, i)
    """

    def __init__(
        self,
        input_channels: int = 256,
        projection_dim: int = 32,
        output_dim: int = 128,
        top_matches: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        if projection_dim % 4 != 0:
            raise ValueError("projection_dim must be divisible by 4 " "for GroupNorm.")

        if top_matches <= 0:
            raise ValueError("top_matches must be positive.")

        self.output_dim = output_dim
        self.top_matches = top_matches

        # Reduce each local 256-dimensional CNN feature to a
        # smaller learned representation before pair comparison.
        self.local_projection = nn.Sequential(
            nn.Conv2d(
                input_channels,
                projection_dim,
                kernel_size=1,
                bias=False,
            ),
            nn.GroupNorm(
                num_groups=4,
                num_channels=projection_dim,
            ),
            nn.GELU(),
        )

        # Six symmetric statistics are extracted from the local
        # similarity matrix and converted into a learned vector.
        self.summary_network = nn.Sequential(
            nn.Linear(6, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, output_dim),
            nn.GELU(),
            nn.LayerNorm(output_dim),
        )

    def forward(
        self,
        spatial_features: torch.Tensor,
    ) -> torch.Tensor:
        if spatial_features.ndim != 5:
            raise ValueError(
                "Expected spatial feature shape "
                "(B,N,C,H,W), received "
                f"{tuple(spatial_features.shape)}"
            )

        (
            batch_size,
            num_pieces,
            channels,
            height,
            width,
        ) = spatial_features.shape

        flat_features = spatial_features.reshape(
            batch_size * num_pieces,
            channels,
            height,
            width,
        )

        projected = self.local_projection(flat_features)

        projection_dim = projected.shape[1]
        number_of_locations = height * width

        # (B*N, D, H, W)
        # -> (B, N, H*W, D)
        local_tokens = projected.flatten(start_dim=2).transpose(1, 2)

        local_tokens = local_tokens.reshape(
            batch_size,
            num_pieces,
            number_of_locations,
            projection_dim,
        )

        # Cosine-normalised local representations.
        local_tokens = F.normalize(
            local_tokens,
            dim=-1,
        )

        # Compare every local position of piece i with every
        # local position of piece j.
        #
        # Output:
        # (B, N, N, S, S)
        #
        # where S = H * W.
        similarities = torch.einsum(
            "bisd,bjtd->bijst",
            local_tokens,
            local_tokens,
        )

        # Best location in piece j for each location in piece i.
        row_best = similarities.max(dim=-1).values

        # Best location in piece i for each location in piece j.
        column_best = similarities.max(dim=-2).values

        row_best_mean = row_best.mean(dim=-1)
        column_best_mean = column_best.mean(dim=-1)

        row_best_std = row_best.std(
            dim=-1,
            unbiased=False,
        )

        column_best_std = column_best.std(
            dim=-1,
            unbiased=False,
        )

        # Combining both directions makes these statistics
        # invariant to swapping piece i and piece j.
        bidirectional_best_mean = 0.5 * (row_best_mean + column_best_mean)

        bidirectional_best_std = 0.5 * (row_best_std + column_best_std)

        flat_similarities = similarities.flatten(start_dim=-2)

        overall_mean = flat_similarities.mean(dim=-1)

        overall_std = flat_similarities.std(
            dim=-1,
            unbiased=False,
        )

        strongest_match = flat_similarities.max(dim=-1).values

        effective_top_matches = min(
            self.top_matches,
            flat_similarities.shape[-1],
        )

        strongest_matches_mean = flat_similarities.topk(
            k=effective_top_matches,
            dim=-1,
        ).values.mean(dim=-1)

        symmetric_statistics = torch.stack(
            [
                bidirectional_best_mean,
                bidirectional_best_std,
                overall_mean,
                overall_std,
                strongest_match,
                strongest_matches_mean,
            ],
            dim=-1,
        )

        interaction_vectors = self.summary_network(symmetric_statistics)

        return interaction_vectors


class SpatialCompatibilityHead(nn.Module):
    """
    Combine global context and learned local spatial evidence.

    Global symmetric features:
        z_i + z_j
        |z_i - z_j|
        z_i * z_j
        global puzzle reference

    Spatial feature:
        symmetric local interaction vector
    """

    def __init__(
        self,
        embedding_dim: int = 256,
        spatial_interaction_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        input_dim = 4 * embedding_dim + spatial_interaction_dim

        self.network = nn.Sequential(
            nn.Linear(input_dim, 384),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(384, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        piece_a: torch.Tensor,
        piece_b: torch.Tensor,
        global_reference: torch.Tensor,
        spatial_interaction: torch.Tensor,
    ) -> torch.Tensor:
        pair_features = torch.cat(
            [
                piece_a + piece_b,
                torch.abs(piece_a - piece_b),
                piece_a * piece_b,
                global_reference,
                spatial_interaction,
            ],
            dim=-1,
        )

        return self.network(pair_features).squeeze(-1)


class FullSpatialContextModel(nn.Module):
    """
    Complete context-aware model with spatial pair interaction.

    Input:
        pieces: (B, N, 4, H, W)

    Output:
        symmetric adjacency logits: (B, N, N)
    """

    def __init__(
        self,
        input_channels: int = 4,
        embedding_dim: int = 256,
        spatial_projection_dim: int = 32,
        spatial_interaction_dim: int = 128,
    ) -> None:
        super().__init__()

        self.embedding_dim = embedding_dim

        self.piece_encoder = CustomPieceCNN(
            input_channels=input_channels,
            embedding_dim=embedding_dim,
        )

        self.context_model = GlobalContextModel(
            embedding_dim=embedding_dim,
        )

        self.spatial_interaction = SymmetricSpatialInteraction(
            input_channels=256,
            projection_dim=spatial_projection_dim,
            output_dim=spatial_interaction_dim,
        )

        self.compatibility_head = SpatialCompatibilityHead(
            embedding_dim=embedding_dim,
            spatial_interaction_dim=(spatial_interaction_dim),
        )

    def encode_puzzles(
        self,
        pieces: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if pieces.ndim != 5:
            raise ValueError(
                "Expected pieces shape (B,N,C,H,W), " f"received {tuple(pieces.shape)}"
            )

        (
            batch_size,
            num_pieces,
            channels,
            height,
            width,
        ) = pieces.shape

        flat_pieces = pieces.reshape(
            batch_size * num_pieces,
            channels,
            height,
            width,
        )

        (
            flat_spatial,
            flat_embeddings,
        ) = self.piece_encoder(flat_pieces)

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
        spatial_features: torch.Tensor,
        contextual_embeddings: torch.Tensor,
        global_reference: torch.Tensor,
        valid_piece_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _, num_pieces, _ = contextual_embeddings.shape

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

        spatial_pair_features = self.spatial_interaction(spatial_features)

        logits = self.compatibility_head(
            piece_a=piece_i,
            piece_b=piece_j,
            global_reference=global_pairs,
            spatial_interaction=(spatial_pair_features),
        )

        diagonal_mask = torch.eye(
            num_pieces,
            dtype=torch.bool,
            device=logits.device,
        ).unsqueeze(0)

        logits = logits.masked_fill(
            diagonal_mask,
            -1e9,
        )

        if valid_piece_mask is not None:
            valid_piece_mask = valid_piece_mask.bool()

            pair_mask = valid_piece_mask.unsqueeze(2) & valid_piece_mask.unsqueeze(1)

            logits = logits.masked_fill(
                ~pair_mask,
                -1e9,
            )

        return logits

    def forward(
        self,
        pieces: torch.Tensor,
        valid_piece_mask: torch.Tensor | None = None,
    ) -> ContextModelOutput:
        (
            spatial_features,
            piece_embeddings,
        ) = self.encode_puzzles(pieces)

        (
            contextual_embeddings,
            global_reference,
        ) = self.context_model(
            piece_embeddings,
            valid_piece_mask=valid_piece_mask,
        )

        adjacency_logits = self.predict_adjacency_logits(
            spatial_features=spatial_features,
            contextual_embeddings=(contextual_embeddings),
            global_reference=global_reference,
            valid_piece_mask=(valid_piece_mask),
        )

        return ContextModelOutput(
            piece_embeddings=piece_embeddings,
            contextual_embeddings=(contextual_embeddings),
            global_reference=global_reference,
            adjacency_logits=adjacency_logits,
        )
