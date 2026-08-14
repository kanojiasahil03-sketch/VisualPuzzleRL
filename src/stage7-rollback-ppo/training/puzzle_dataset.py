from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class PuzzleDataset(Dataset):
    """
    Loads one complete puzzle per dataset item.

    Model input:
        pieces: (N, 4, image_size, image_size)

    Training target:
        adjacency: (N, N)

    Metadata such as bbox, original image and source coordinates
    is not returned to the model.
    """

    def __init__(
        self,
        split_dir: str | Path,
        image_size: int = 128,
        shuffle_piece_order: bool = True,
    ):
        self.split_dir = Path(split_dir)
        self.image_size = image_size
        self.shuffle_piece_order = shuffle_piece_order

        self.puzzle_dirs = sorted(
            path
            for path in self.split_dir.glob("puzzle_*")
            if path.is_dir() and (path / "metadata.json").exists()
        )

        if not self.puzzle_dirs:
            raise RuntimeError(f"No puzzle folders found in {self.split_dir}")

    def __len__(self) -> int:
        return len(self.puzzle_dirs)

    def _load_piece(self, piece_path: Path) -> torch.Tensor:
        """
        Load an RGBA piece and resize it to a fixed square.

        RGB channels are scaled to [0, 1].
        Alpha remains as the fourth channel.
        """
        with Image.open(piece_path) as image:
            image = image.convert("RGBA")
            image.thumbnail(
                (self.image_size, self.image_size),
                Image.Resampling.LANCZOS,
            )

            canvas = Image.new(
                "RGBA",
                (self.image_size, self.image_size),
                (0, 0, 0, 0),
            )

            x = (self.image_size - image.width) // 2
            y = (self.image_size - image.height) // 2

            canvas.paste(image, (x, y), image)

        array = np.asarray(canvas, dtype=np.float32) / 255.0

        tensor = torch.from_numpy(array).permute(2, 0, 1)

        return tensor

    @staticmethod
    def _build_adjacency(
        num_pieces: int,
        true_edges: list[list[int]],
    ) -> torch.Tensor:
        adjacency = torch.zeros(
            num_pieces,
            num_pieces,
            dtype=torch.float32,
        )

        for piece_a, piece_b in true_edges:
            adjacency[piece_a, piece_b] = 1.0
            adjacency[piece_b, piece_a] = 1.0

        return adjacency

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        puzzle_dir = self.puzzle_dirs[index]

        with open(
            puzzle_dir / "metadata.json",
            encoding="utf-8",
        ) as file:
            metadata = json.load(file)

        pieces_metadata = sorted(
            metadata["pieces"],
            key=lambda item: int(item["piece_id"]),
        )

        piece_tensors = []

        for piece in pieces_metadata:
            piece_path = puzzle_dir / piece["piece_image_path"]
            piece_tensors.append(self._load_piece(piece_path))

        pieces = torch.stack(piece_tensors)

        adjacency = self._build_adjacency(
            num_pieces=int(metadata["num_pieces"]),
            true_edges=metadata["true_edges"],
        )

        if self.shuffle_piece_order:
            permutation = torch.randperm(len(piece_tensors))

            pieces = pieces[permutation]
            adjacency = adjacency[permutation][:, permutation]

        valid_piece_mask = torch.ones(
            pieces.shape[0],
            dtype=torch.bool,
        )

        return {
            "pieces": pieces,
            "adjacency": adjacency,
            "valid_piece_mask": valid_piece_mask,
            "puzzle_name": puzzle_dir.name,
        }
