from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from piece_context_spatial_encoder import FullSpatialContextModel


@dataclass(frozen=True)
class CandidateEdge:
    """One ranked candidate adjacency edge."""

    piece_i: int
    piece_j: int
    probability: float
    rank: int

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


class SpatialCandidateEdgeExtractor:
    """
    Convert spatial-context adjacency probabilities into a
    ranked top-K candidate-edge list.

    Ground-truth adjacency is never supplied to this class.

    Input:
        observable RGBA puzzle pieces

    Output:
        ranked unordered candidate pairs
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        top_k: int = 50,
        device: str | torch.device | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.top_k = top_k

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: "
                f"{self.checkpoint_path}"
            )

        if top_k <= 0:
            raise ValueError(
                "top_k must be positive."
            )

        if device is None:
            self.device = torch.device(
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )
        else:
            self.device = torch.device(device)

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location=self.device,
            weights_only=False,
        )

        self.model = FullSpatialContextModel(
            input_channels=checkpoint.get(
                "input_channels",
                4,
            ),
            embedding_dim=checkpoint.get(
                "embedding_dim",
                256,
            ),
            spatial_projection_dim=checkpoint.get(
                "spatial_projection_dim",
                32,
            ),
            spatial_interaction_dim=checkpoint.get(
                "spatial_interaction_dim",
                128,
            ),
        ).to(self.device)

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()

        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @torch.inference_mode()
    def extract(
        self,
        pieces: torch.Tensor,
        valid_piece_mask: torch.Tensor | None = None,
    ) -> list[CandidateEdge]:
        """
        Extract the highest-ranked candidate edges.

        Parameters
        ----------
        pieces:
            Tensor with shape (N, C, H, W).

        valid_piece_mask:
            Boolean tensor with shape (N,). True indicates
            a real puzzle piece rather than padding.

        Returns
        -------
        Candidate edges sorted from highest to lowest
        predicted adjacency probability.
        """
        if pieces.ndim != 4:
            raise ValueError(
                "pieces must have shape (N,C,H,W), "
                f"received {tuple(pieces.shape)}"
            )

        number_of_slots = pieces.shape[0]

        if valid_piece_mask is None:
            valid_piece_mask = torch.ones(
                number_of_slots,
                dtype=torch.bool,
            )

        if valid_piece_mask.shape != (
            number_of_slots,
        ):
            raise ValueError(
                "valid_piece_mask must have shape (N,), "
                f"received "
                f"{tuple(valid_piece_mask.shape)}"
            )

        pieces = pieces.to(
            self.device,
            dtype=torch.float32,
        )

        valid_piece_mask = valid_piece_mask.to(
            self.device,
            dtype=torch.bool,
        )

        number_of_valid_pieces = int(
            valid_piece_mask.sum().item()
        )

        possible_pairs = (
            number_of_valid_pieces
            * (number_of_valid_pieces - 1)
            // 2
        )

        if self.top_k > possible_pairs:
            raise ValueError(
                f"top_k={self.top_k} exceeds the "
                f"number of valid unordered pairs: "
                f"{possible_pairs}"
            )

        output = self.model(
            pieces.unsqueeze(0),
            valid_piece_mask=(
                valid_piece_mask.unsqueeze(0)
            ),
        )

        probability_matrix = torch.sigmoid(
            output.adjacency_logits[0]
        )

        upper_triangle = torch.triu(
            torch.ones(
                number_of_slots,
                number_of_slots,
                dtype=torch.bool,
                device=self.device,
            ),
            diagonal=1,
        )

        pair_mask = (
            upper_triangle
            & valid_piece_mask[:, None]
            & valid_piece_mask[None, :]
        )

        pair_indices = torch.nonzero(
            pair_mask,
            as_tuple=False,
        )

        pair_probabilities = probability_matrix[
            pair_mask
        ]

        sorted_positions = torch.argsort(
            pair_probabilities,
            descending=True,
            stable=True,
        )

        selected_positions = sorted_positions[
            : self.top_k
        ]

        selected_indices = pair_indices[
            selected_positions
        ]

        selected_probabilities = (
            pair_probabilities[selected_positions]
        )

        candidates: list[CandidateEdge] = []

        for rank, (
            indices,
            probability,
        ) in enumerate(
            zip(
                selected_indices.cpu().tolist(),
                selected_probabilities.cpu().tolist(),
            ),
            start=1,
        ):
            piece_i, piece_j = indices

            candidates.append(
                CandidateEdge(
                    piece_i=int(piece_i),
                    piece_j=int(piece_j),
                    probability=float(probability),
                    rank=rank,
                )
            )

        return candidates
