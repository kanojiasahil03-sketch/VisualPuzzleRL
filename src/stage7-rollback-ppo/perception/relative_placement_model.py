from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class DirectionalSpatialCorrelation(nn.Module):
    """
    Learn directional spatial evidence between two piece feature maps.

    Input:
        spatial_i: (M, 256, H, W)
        spatial_j: (M, 256, H, W)

    Output:
        directional feature: (M, output_dim)

    Unlike the adjacency spatial interaction, this module is intentionally
    directional. Swapping i and j reverses the spatial relationship.
    """

    def __init__(
        self,
        input_channels: int = 256,
        projection_dim: int = 32,
        output_dim: int = 128,
        spatial_height: int = 8,
        spatial_width: int = 8,
    ) -> None:
        super().__init__()

        self.spatial_height = spatial_height
        self.spatial_width = spatial_width

        self.project = nn.Sequential(
            nn.Conv2d(
                input_channels,
                projection_dim,
                kernel_size=1,
                bias=False,
            ),
            nn.GroupNorm(
                num_groups=8,
                num_channels=projection_dim,
            ),
            nn.GELU(),
        )

        number_of_shift_y = 2 * spatial_height - 1
        number_of_shift_x = 2 * spatial_width - 1

        self.number_of_shifts = number_of_shift_y * number_of_shift_x

        # ---------------------------------------------------------
        # Precompute mapping:
        #
        # location in piece i
        #          +
        # location in piece j
        #
        #          ↓
        #
        # relative spatial shift bin
        # ---------------------------------------------------------

        shift_indices = []

        for yi in range(spatial_height):
            for xi in range(spatial_width):
                for yj in range(spatial_height):
                    for xj in range(spatial_width):

                        dy = yj - yi
                        dx = xj - xi

                        dy_index = dy + spatial_height - 1
                        dx_index = dx + spatial_width - 1

                        shift_index = dy_index * number_of_shift_x + dx_index

                        shift_indices.append(shift_index)

        shift_indices = torch.tensor(
            shift_indices,
            dtype=torch.long,
        )

        shift_counts = torch.bincount(
            shift_indices,
            minlength=self.number_of_shifts,
        ).float()

        shift_counts = shift_counts.clamp_min(1.0)

        self.register_buffer(
            "shift_indices",
            shift_indices,
        )

        self.register_buffer(
            "shift_counts",
            shift_counts,
        )

        self.summary_network = nn.Sequential(
            nn.Linear(
                self.number_of_shifts,
                256,
            ),
            nn.GELU(),
            nn.Linear(
                256,
                output_dim,
            ),
            nn.LayerNorm(output_dim),
        )

    def forward(
        self,
        spatial_i: torch.Tensor,
        spatial_j: torch.Tensor,
    ) -> torch.Tensor:

        if spatial_i.shape != spatial_j.shape:
            raise ValueError("spatial_i and spatial_j must have the same shape.")

        if spatial_i.ndim != 4:
            raise ValueError("Expected spatial tensors with shape " "(M,C,H,W).")

        _, _, height, width = spatial_i.shape

        if height != self.spatial_height or width != self.spatial_width:
            raise ValueError(
                f"Expected spatial size "
                f"{self.spatial_height}x{self.spatial_width}, "
                f"received {height}x{width}."
            )

        feature_i = self.project(spatial_i)
        feature_j = self.project(spatial_j)

        # Normalize channel vectors so the correlation is cosine-like.
        feature_i = F.normalize(
            feature_i,
            p=2,
            dim=1,
        )

        feature_j = F.normalize(
            feature_j,
            p=2,
            dim=1,
        )

        feature_i = feature_i.flatten(2)
        feature_j = feature_j.flatten(2)

        # (M, 64, 64)
        correlation = torch.einsum(
            "mcp,mcq->mpq",
            feature_i,
            feature_j,
        )

        batch_size = correlation.shape[0]

        correlation_flat = correlation.reshape(
            batch_size,
            -1,
        )

        shift_indices = self.shift_indices.unsqueeze(0).expand(
            batch_size,
            -1,
        )

        shift_scores = torch.zeros(
            batch_size,
            self.number_of_shifts,
            dtype=correlation.dtype,
            device=correlation.device,
        )

        shift_scores.scatter_add_(
            dim=1,
            index=shift_indices,
            src=correlation_flat,
        )

        shift_scores = shift_scores / self.shift_counts.unsqueeze(0)

        return self.summary_network(shift_scores)


class RelativePlacementHead(nn.Module):
    """
    Predict normalized relative translation:

        piece_i -> piece_j = (dx, dy)

    Inputs are all observable at inference time:
      - frozen contextual embeddings
      - frozen global context
      - frozen spatial feature maps
      - raw PNG width/height

    No bbox or source coordinates are inputs.
    """

    def __init__(
        self,
        embedding_dim: int = 256,
        spatial_channels: int = 256,
        spatial_projection_dim: int = 32,
        spatial_feature_dim: int = 128,
    ) -> None:
        super().__init__()

        self.directional_spatial = DirectionalSpatialCorrelation(
            input_channels=spatial_channels,
            projection_dim=spatial_projection_dim,
            output_dim=spatial_feature_dim,
        )

        # Ordered contextual features:
        #
        # zi
        # zj
        # zj - zi
        # |zj - zi|
        # zi * zj
        # global reference
        #
        # = 6 * embedding_dim
        #
        # Plus:
        # spatial directional feature = 128
        # observable size geometry = 6

        input_dim = 6 * embedding_dim + spatial_feature_dim + 6

        self.regressor = nn.Sequential(
            nn.Linear(
                input_dim,
                512,
            ),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(
                512,
                256,
            ),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(
                256,
                128,
            ),
            nn.GELU(),
            nn.Linear(
                128,
                2,
            ),
        )

    @staticmethod
    def geometry_features(
        size_i: torch.Tensor,
        size_j: torch.Tensor,
    ) -> torch.Tensor:
        """
        size_i / size_j:
            (M, 2) containing observable [width, height].

        Returns six observable geometry features.
        """

        size_i = size_i.float()
        size_j = size_j.float()

        diag_i = torch.linalg.vector_norm(
            size_i,
            dim=-1,
            keepdim=True,
        ).clamp_min(1e-6)

        diag_j = torch.linalg.vector_norm(
            size_j,
            dim=-1,
            keepdim=True,
        ).clamp_min(1e-6)

        pair_scale = 0.5 * (diag_i + diag_j)

        normalized_i = size_i / pair_scale
        normalized_j = size_j / pair_scale

        log_ratio = torch.log((size_j + 1e-6) / (size_i + 1e-6))

        return torch.cat(
            [
                normalized_i,
                normalized_j,
                log_ratio,
            ],
            dim=-1,
        )

    def _predict_one_direction(
        self,
        contextual_i: torch.Tensor,
        contextual_j: torch.Tensor,
        global_reference: torch.Tensor,
        spatial_i: torch.Tensor,
        spatial_j: torch.Tensor,
        size_i: torch.Tensor,
        size_j: torch.Tensor,
    ) -> torch.Tensor:

        difference = contextual_j - contextual_i

        spatial_feature = self.directional_spatial(
            spatial_i,
            spatial_j,
        )

        geometry = self.geometry_features(
            size_i,
            size_j,
        )

        features = torch.cat(
            [
                contextual_i,
                contextual_j,
                difference,
                torch.abs(difference),
                contextual_i * contextual_j,
                global_reference,
                spatial_feature,
                geometry,
            ],
            dim=-1,
        )

        return self.regressor(features)

    def forward(
        self,
        contextual_i: torch.Tensor,
        contextual_j: torch.Tensor,
        global_reference: torch.Tensor,
        spatial_i: torch.Tensor,
        spatial_j: torch.Tensor,
        size_i: torch.Tensor,
        size_j: torch.Tensor,
    ) -> torch.Tensor:
        """
        Return normalized (dx, dy).

        Exact antisymmetry is enforced:

            prediction(j -> i)
            =
            -prediction(i -> j)
        """

        prediction_ij = self._predict_one_direction(
            contextual_i=contextual_i,
            contextual_j=contextual_j,
            global_reference=global_reference,
            spatial_i=spatial_i,
            spatial_j=spatial_j,
            size_i=size_i,
            size_j=size_j,
        )

        prediction_ji = self._predict_one_direction(
            contextual_i=contextual_j,
            contextual_j=contextual_i,
            global_reference=global_reference,
            spatial_i=spatial_j,
            spatial_j=spatial_i,
            size_i=size_j,
            size_j=size_i,
        )

        return 0.5 * (prediction_ij - prediction_ji)
