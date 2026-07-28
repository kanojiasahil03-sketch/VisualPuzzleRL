#!/usr/bin/env python3
"""Train VisualPuzzleRL's pixel-based visual-context compatibility head.

The split is performed at puzzle/source-image level before pair generation,
preventing candidate pairs from the same puzzle leaking into validation.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from visual_context_model import VisualContextModel, preprocess_piece


def source_group(metadata: dict[str, Any], puzzle_dir: Path) -> str:
    """Return a source-image identity when metadata contains one.

    Falls back to the puzzle directory name. For strict source-image splitting,
    metadata should contain source_image/source_image_path/original_image.
    """
    keys = (
        "source_image",
        "source_image_path",
        "original_image",
        "original_image_path",
        "image_path",
        "source_path",
    )
    for key in keys:
        value = metadata.get(key)
        if value:
            return Path(str(value)).name
    return puzzle_dir.name


def resolve_existing(puzzle_dir: Path, value: str | None) -> str | None:
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = puzzle_dir / path
    return str(path) if path.exists() else None


def load_puzzle_data(puzzle_dir: Path):
    metadata = json.loads((puzzle_dir / "metadata.json").read_text())
    pieces = metadata.get("pieces", [])
    piece_paths: list[str] = []
    mask_paths: list[str | None] = []
    piece_ids: list[int] = []

    for index, piece in enumerate(pieces):
        pid = int(piece.get("piece_id", index))
        piece_ids.append(pid)

        image_value = (
            piece.get("piece_image_path")
            or piece.get("image_path")
            or piece.get("piece_path")
        )
        image_path = resolve_existing(puzzle_dir, image_value)
        if image_path is None:
            fallbacks = [
                puzzle_dir / f"piece_{pid:03d}.png",
                puzzle_dir / "pieces" / f"piece_{pid:03d}.png",
                puzzle_dir / f"piece_{pid}.png",
                puzzle_dir / "pieces" / f"piece_{pid}.png",
            ]
            image_path = next((str(p) for p in fallbacks if p.exists()), None)
        if image_path is None:
            raise FileNotFoundError(f"No image found for piece {pid} in {puzzle_dir}")
        piece_paths.append(image_path)

        mask_path = resolve_existing(puzzle_dir, piece.get("mask_path"))
        if mask_path is None:
            mask_fallbacks = [
                puzzle_dir / "masks" / f"piece_{pid:03d}.bmp",
                puzzle_dir / "masks" / f"piece_{pid:03d}.png",
                puzzle_dir / "masks" / f"piece_{pid}.bmp",
                puzzle_dir / "masks" / f"piece_{pid}.png",
            ]
            mask_path = next((str(p) for p in mask_fallbacks if p.exists()), None)
        mask_paths.append(mask_path)

    true_edges: set[tuple[int, int]] = set()
    for edge in metadata.get("true_edges", []):
        if not isinstance(edge, (list, tuple)) or len(edge) < 2:
            continue
        a, b = edge[0], edge[1]
        if isinstance(a, (list, tuple)):
            a = a[0]
        if isinstance(b, (list, tuple)):
            b = b[0]
        a, b = int(a), int(b)
        true_edges.add((a, b))
        true_edges.add((b, a))

    return metadata, piece_ids, piece_paths, mask_paths, true_edges


def encode_puzzle(model, piece_paths, mask_paths, device):
    tensors = [
        preprocess_piece(path, mask_paths[i] if i < len(mask_paths) else None)
        for i, path in enumerate(piece_paths)
    ]
    batch = torch.stack(tensors).to(device)
    embeddings = model.encode_pieces(batch).cpu()
    return embeddings, model.compute_global_context(embeddings)


def build_pair_dataset(model, embeddings, z_global, piece_ids, true_edges):
    features, labels = [], []
    for i in range(len(piece_ids)):
        for j in range(i + 1, len(piece_ids)):
            features.append(
                model.build_pair_features(
                    embeddings[i], embeddings[j], z_global
                ).squeeze(0)
            )
            labels.append(float((piece_ids[i], piece_ids[j]) in true_edges))
    if not features:
        return torch.empty((0, 2560)), torch.empty((0,))
    return torch.stack(features), torch.tensor(labels, dtype=torch.float32)


def auc_score(labels: np.ndarray, scores: np.ndarray) -> float:
    try:
        from sklearn.metrics import roc_auc_score

        return float(roc_auc_score(labels, scores))
    except Exception:
        pos, neg = scores[labels == 1], scores[labels == 0]
        if len(pos) == 0 or len(neg) == 0:
            return 0.5
        return float(
            sum((neg < p).sum() + 0.5 * (neg == p).sum() for p in pos)
            / (len(pos) * len(neg))
        )


def split_puzzles(records, val_fraction: float, seed: int):
    """Split whole source-image groups, never individual candidate pairs."""
    groups: dict[str, list] = {}
    for record in records:
        groups.setdefault(record["group"], []).append(record)
    group_names = list(groups)
    random.Random(seed).shuffle(group_names)
    n_val = (
        max(1, round(len(group_names) * val_fraction)) if len(group_names) > 1 else 0
    )
    val_groups = set(group_names[:n_val])
    train = [r for r in records if r["group"] not in val_groups]
    val = [r for r in records if r["group"] in val_groups]
    if not train or not val:
        raise RuntimeError(
            "Need at least two puzzle/source groups for a train/validation split."
        )
    return train, val


def concatenate(records):
    return torch.cat([r["X"] for r in records]), torch.cat([r["y"] for r in records])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train_dir",
        default="data/ppo_puzzles/train",
    )
    parser.add_argument("--save", default="models/visual_context_model.pt")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument(
        "--val_dir",
        default="data/ppo_puzzles/validation",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    train_dir = ROOT / args.train_dir
    val_dir = ROOT / args.val_dir
    save_path = ROOT / args.save

    if not train_dir.exists():
        raise FileNotFoundError(train_dir)

    if not val_dir.exists():
        raise FileNotFoundError(val_dir)

    print("Loading frozen pretrained ResNet18...")
    model = VisualContextModel()
    model.encoder.to(args.device).eval()

    def load_records(directory: Path, split_name: str):
        records = []

        print(f"\nLoading {split_name} puzzles from {directory}")

        for puzzle_dir in sorted(directory.iterdir()):
            if not puzzle_dir.is_dir():
                continue

            if not (puzzle_dir / "metadata.json").exists():
                continue

            try:
                metadata, piece_ids, piece_paths, mask_paths, true_edges = (
                    load_puzzle_data(puzzle_dir)
                )

                embeddings, z_global = encode_puzzle(
                    model,
                    piece_paths,
                    mask_paths,
                    args.device,
                )

                X, y = build_pair_dataset(
                    model,
                    embeddings,
                    z_global,
                    piece_ids,
                    true_edges,
                )

                if len(y) == 0:
                    continue

                group = source_group(metadata, puzzle_dir)

                records.append(
                    {
                        "name": puzzle_dir.name,
                        "group": group,
                        "X": X,
                        "y": y,
                    }
                )

                print(
                    f"{split_name}/{puzzle_dir.name}: "
                    f"{len(piece_ids)} pieces, "
                    f"{len(y)} pairs, "
                    f"{int(y.sum())} positives, "
                    f"source={group}"
                )

            except Exception as exc:
                print(f"WARNING: skipped {split_name}/{puzzle_dir.name}: {exc}")

        return records

    train_records = load_records(train_dir, "train")
    val_records = load_records(val_dir, "validation")

    if not train_records:
        raise RuntimeError("No valid training puzzles loaded.")

    if not val_records:
        raise RuntimeError("No valid validation puzzles loaded.")

    train_groups = {record["group"] for record in train_records}
    val_groups = {record["group"] for record in val_records}

    overlap = train_groups & val_groups

    if overlap:
        raise RuntimeError(
            f"Training/validation source leakage detected: {sorted(overlap)}"
        )

    X_train, y_train = concatenate(train_records)
    X_val, y_val = concatenate(val_records)

    print()
    print(f"Train: {len(train_records)} puzzles / {len(X_train)} pairs")
    print(f"Val:   {len(val_records)} puzzles / {len(X_val)} pairs")
    print(f"Train source groups: {len(train_groups)}")
    print(f"Val source groups:   {len(val_groups)}")
    print("No training/validation source overlap.")

    # records = []
    # for puzzle_dir in sorted(data_dir.iterdir()):
    #     if not puzzle_dir.is_dir() or not (puzzle_dir / "metadata.json").exists():
    #         continue
    #     try:
    #         metadata, piece_ids, piece_paths, mask_paths, true_edges = load_puzzle_data(puzzle_dir)
    #         embeddings, z_global = encode_puzzle(model, piece_paths, mask_paths, args.device)
    #         X, y = build_pair_dataset(model, embeddings, z_global, piece_ids, true_edges)
    #         if len(y) == 0:
    #             continue
    #         records.append({
    #             "name": puzzle_dir.name,
    #             "group": source_group(metadata, puzzle_dir),
    #             "X": X,
    #             "y": y,
    #         })
    #         print(f"{puzzle_dir.name}: {len(piece_ids)} pieces, {len(y)} pairs, {int(y.sum())} positives")
    #     except Exception as exc:
    #         print(f"WARNING: skipped {puzzle_dir.name}: {exc}")

    # if len(records) < 2:
    #     raise RuntimeError("Fewer than two valid puzzles were loaded.")

    # train_records, val_records = split_puzzles(records, args.val_fraction, args.seed)
    # X_train, y_train = concatenate(train_records)
    # X_val, y_val = concatenate(val_records)
    # print(f"Train: {len(train_records)} puzzles / {len(X_train)} pairs")
    # print(f"Val:   {len(val_records)} puzzles / {len(X_val)} pairs")
    # print("Validation groups:", sorted({r['group'] for r in val_records}))

    train_pos = float(y_train.sum())
    pos_weight = torch.tensor([(len(y_train) - train_pos) / max(train_pos, 1.0)])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.head.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=20, factor=0.5
    )
    loader = DataLoader(
        TensorDataset(X_train, y_train), batch_size=args.batch_size, shuffle=True
    )

    best_loss, best_state = float("inf"), None
    for epoch in range(1, args.epochs + 1):
        model.head.train()
        total = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model.head(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(xb)

        model.head.eval()
        with torch.no_grad():
            val_logits = model.head(X_val)
            val_loss = float(criterion(val_logits, y_val))
            probs = torch.sigmoid(val_logits).numpy()
            labels = y_val.numpy()
            auc = auc_score(labels, probs)
            preds = probs >= 0.5
            tp = int(((preds == 1) & (labels == 1)).sum())
            precision = tp / max(int(preds.sum()), 1)
            recall = tp / max(int((labels == 1).sum()), 1)

        scheduler.step(val_loss)
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = copy.deepcopy(model.head.state_dict())
        if epoch <= 5 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:3d} train={total / len(X_train):.4f} val={val_loss:.4f} AUC={auc:.4f} P={precision:.3f} R={recall:.3f}"
            )

    model.head.load_state_dict(best_state)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(save_path))
    print(f"Best puzzle-level validation loss: {best_loss:.4f}")


if __name__ == "__main__":
    main()
