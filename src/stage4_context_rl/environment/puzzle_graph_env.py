"""
environment/puzzle_graph_env.py

Graph-based puzzle assembly environment for RL agent.

The puzzle is represented as a DUAL GRAPH:
  Graph A (placed_graph):    nodes = placed pieces, edges = adjacency
  Graph B (candidate_graph): nodes = unplaced pieces, edges = compatibility

State at each timestep:
  Z_global:         (256,)  — global context from Set Transformer
  placed_graph:     dict    — placed pieces + adjacency scores
  candidate_graph:  dict    — unplaced pieces + compatibility scores
  occupancy_grid:   (G, G)  — which grid cells are filled

Action (two-step):
  Step 1: select piece index from unplaced set
  Step 2: select (x, y, rotation_bin) for that piece

Reward:
  + edge_compatibility:  do placed piece edges fit neighbours?
  + colour_continuity:   does colour gradient match neighbours?
  + progress_bonus:      completion fraction improvement
  - overlap_penalty:     piece placed on occupied cell
  - invalid_penalty:     piece selected already placed
  pixel_similarity:      ONLY at episode end (final reward)

No reference image in RL state.
No hand-crafted heuristics.
RL learns everything from reward signal.
"""

import numpy as np
import torch
import torch.nn.functional as F
import gymnasium as gym
from gymnasium import spaces
from PIL import Image
import random, sys, os, glob

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

PIECE_SIZE  = 64
REF_SIZE    = 256
GRID_SIZE   = 8      # 8x8 placement grid (64 cells)
N_ROT_BINS  = 8
N_PLACEMENTS = GRID_SIZE * GRID_SIZE * N_ROT_BINS  # 512      # 45-degree rotation steps
MAX_PIECES  = 100
EMBED_DIM   = 256


def load_image(path, size):
    img = Image.open(path).convert("RGB")
    img = img.resize((size, size), Image.BILINEAR)
    return np.array(img, dtype=np.uint8)


def image_to_tensor(img, size=PIECE_SIZE):
    pil = Image.fromarray(img).resize((size, size), Image.BILINEAR)
    arr = np.array(pil, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)  # (3, H, W)


def rotate_image(img, angle_deg):
    pil = Image.fromarray(img.astype(np.uint8))
    return np.array(pil.rotate(float(angle_deg), resample=Image.BILINEAR))


def colour_histogram(img, bins=8):
    """
    Compact colour descriptor — histogram per RGB channel.
    Returns (bins*3,) float32 vector normalised to [0,1].
    Pure numpy, no OpenCV.
    """
    hist = []
    img_f = img.astype(np.float32) / 255.0
    for c in range(3):
        h, _ = np.histogram(img_f[:,:,c], bins=bins, range=(0,1))
        hist.append(h.astype(np.float32))
    hist = np.concatenate(hist)
    return hist / (hist.sum() + 1e-8)


def colour_gradient(img):
    """
    Dominant gradient direction and strength from colour.
    Returns (6,) vector:
      mean_r, mean_g, mean_b (average colour)
      grad_r, grad_g, grad_b (vertical gradient — top vs bottom half)
    """
    img_f = img.astype(np.float32) / 255.0
    h = img_f.shape[0] // 2
    top    = img_f[:h].mean(axis=(0,1))
    bottom = img_f[h:].mean(axis=(0,1))
    mean   = img_f.mean(axis=(0,1))
    grad   = top - bottom  # positive = lighter at top
    return np.concatenate([mean, grad]).astype(np.float32)


def edge_compatibility(piece_a, piece_b, side_a, side_b):
    """
    Colour-based edge compatibility between two piece edges.
    side: 0=top, 1=right, 2=bottom, 3=left

    Extracts a strip of pixels along each edge,
    compares colour profiles.
    Returns scalar in [0, 1].
    """
    def get_edge_strip(img, side, width=4):
        if side == 0: return img[:width, :].astype(np.float32)
        if side == 1: return img[:, -width:].astype(np.float32)
        if side == 2: return img[-width:, :].astype(np.float32)
        if side == 3: return img[:, :width].astype(np.float32)

    strip_a = get_edge_strip(piece_a, side_a)
    strip_b = get_edge_strip(piece_b, side_b)

    # Resize strips to same shape for comparison
    min_size = min(strip_a.shape[0], strip_b.shape[0],
                   strip_a.shape[1], strip_b.shape[1])
    if min_size < 1:
        return 0.0

    pil_a = Image.fromarray(strip_a.astype(np.uint8)).resize(
        (min_size, min_size), Image.BILINEAR)
    pil_b = Image.fromarray(strip_b.astype(np.uint8)).resize(
        (min_size, min_size), Image.BILINEAR)

    a = np.array(pil_a).astype(np.float32) / 255.0
    b = np.array(pil_b).astype(np.float32) / 255.0
    mse = np.mean((a - b) ** 2)
    return float(np.exp(-mse * 8.0))


class GraphState:
    """
    Maintains the dual graph state of the puzzle.

    Graph A (placed): tracks what has been placed and how well
    Graph B (candidates): tracks unplaced pieces and their compatibility
    """

    def __init__(self, n_pieces, grid_size=GRID_SIZE):
        self.n_pieces   = n_pieces
        self.grid_size  = grid_size
        self.reset()

    def reset(self):
        self.placed     = {}   # piece_id → {gx, gy, rot, image}
        self.occupancy  = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        self.adj_scores = {}   # (id_a, id_b) → compatibility score
        self.n_placed   = 0

    def place(self, piece_id, gx, gy, rot, piece_img):
        self.placed[piece_id] = {
            "gx": gx, "gy": gy, "rot": rot, "image": piece_img
        }
        self.occupancy[gy, gx] = 1.0
        self.n_placed += 1

    def get_neighbours(self, gx, gy):
        """Return list of (piece_id, side_of_neighbour) for adjacent cells."""
        neighbours = []
        for pid, info in self.placed.items():
            dx = info["gx"] - gx
            dy = info["gy"] - gy
            if abs(dx) + abs(dy) == 1:  # adjacent
                if   dx ==  1: side = 3  # neighbour is to the right → its left side
                elif dx == -1: side = 1  # neighbour is to the left → its right side
                elif dy ==  1: side = 2  # neighbour is below → its top side
                elif dy == -1: side = 0  # neighbour is above → its bottom side
                neighbours.append((pid, side, info["image"]))
        return neighbours

    def compute_adjacency_reward(self, piece_id, gx, gy, piece_img):
        """
        Compute edge compatibility reward for a newly placed piece.
        Checks all 4 sides against placed neighbours.
        """
        neighbours = self.get_neighbours(gx, gy)
        if not neighbours:
            return 0.3  # small bonus for first placement

        scores = []
        for nb_id, nb_side, nb_img in neighbours:
            # Side of the new piece facing the neighbour
            new_side = {3:1, 1:3, 2:0, 0:2}[nb_side]
            score = edge_compatibility(piece_img, nb_img, new_side, nb_side)
            scores.append(score)
            self.adj_scores[(min(piece_id,nb_id), max(piece_id,nb_id))] = score

        return float(np.mean(scores))

    def to_vector(self, max_pieces=MAX_PIECES):
        """
        Compact graph state vector for RL observation.
        Returns (max_pieces * 4 + grid_size^2,) float32
          piece features: [placed(0/1), gx/G, gy/G, rot/8] per piece
          occupancy grid: flattened
        """
        piece_feats = np.zeros((max_pieces, 4), dtype=np.float32)
        for pid, info in self.placed.items():
            if pid < max_pieces:
                piece_feats[pid] = [
                    1.0,
                    info["gx"] / self.grid_size,
                    info["gy"] / self.grid_size,
                    info["rot"] / N_ROT_BINS,
                ]
        return np.concatenate([
            piece_feats.flatten(),
            self.occupancy.flatten(),
        ])


class PuzzleGraphEnv(gym.Env):
    """
    Main RL environment — graph-based puzzle assembly.

    Observation:
      Z_global:     (256,)     — latent puzzle context
      graph_state:  (N*4+G^2,) — placed pieces + occupancy
      piece_embeds: (N, 256)   — contextualised piece embeddings
      piece_colours:(N, 6)     — colour gradient per piece
      piece_idx:    scalar     — which piece is currently selected

    Action (two-step, handled internally):
      Phase 1: select piece  → discrete (N)
      Phase 2: select (gx, gy, rot) → discrete (G*G*R)

    Reward:
      edge_compatibility + colour_continuity + progress
      pixel_similarity ONLY at end of episode
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        image_dir,
        context_model,
        n_pieces=4,
        img_size=256,
        device="cpu",
        use_context=True,
    ):
        super().__init__()
        self.image_dir     = image_dir
        self.context_model = context_model
        self.n_pieces      = n_pieces
        self.img_size      = img_size
        self.device        = device
        self.use_context   = use_context

        exts = ["*.jpg","*.jpeg","*.png","*.JPG","*.JPEG","*.PNG"]
        self.image_paths = []
        for ext in exts:
            self.image_paths += glob.glob(os.path.join(image_dir, ext))
        assert len(self.image_paths) > 0

        print(f"[GraphEnv] {len(self.image_paths)} images | "
              f"n_pieces={n_pieces} | grid={GRID_SIZE}x{GRID_SIZE}")

        # Observation space
        graph_dim   = MAX_PIECES * 4 + GRID_SIZE * GRID_SIZE
        colour_dim  = n_pieces * 6
        obs_dim = (
            EMBED_DIM           # Z_global
            + graph_dim         # graph state
            + n_pieces * EMBED_DIM  # piece context embeddings
            + colour_dim        # colour gradients
            + 1                 # current piece index
        )
        self.observation_space = spaces.Box(
            0.0, 1.0, (obs_dim,), np.float32
        )

        # Two-phase action:
        # Phase 1: select piece (n_pieces)
        # Phase 2: select placement (GRID_SIZE * GRID_SIZE * N_ROT_BINS)
        n_placements = GRID_SIZE * GRID_SIZE * N_ROT_BINS
        self.action_space = spaces.MultiDiscrete([n_pieces, n_placements])

        # Episode state
        self.reference   = None
        self.pieces      = None
        self.graph       = None
        self.Z_global    = None
        self.piece_ctx   = None
        self.piece_embs  = None
        self.steps       = 0
        self.placed_ids  = set()
        self.piece_colours = None

    def _cut_pieces(self, reference, path):
        """Cut reference into irregular pieces using simple fast cutter."""
        sys.path.insert(0, "/home/sahil/puzzle_rl/src/stage4_context_rl")
        from simple_cutter import cut_image_simple
        try:
            pieces = cut_image_simple(path, self.n_pieces)
            for i, p in enumerate(pieces):
                p["id"] = i
            return pieces
        except Exception as e:
            print(f"[GraphEnv] simple_cutter failed ({e}), using grid fallback")
            return self._grid_cut(reference)

    def _grid_cut(self, reference):
        H, W = reference.shape[:2]
        cols = int(np.ceil(np.sqrt(self.n_pieces)))
        rows = int(np.ceil(self.n_pieces / cols))
        cw, ch = W // cols, H // rows
        pieces = []
        for r in range(rows):
            for c in range(cols):
                if len(pieces) >= self.n_pieces: break
                x1,y1 = c*cw, r*ch
                x2,y2 = min(x1+cw,W), min(y1+ch,H)
                crop = reference[y1:y2, x1:x2]
                img  = np.array(Image.fromarray(crop).resize(
                    (PIECE_SIZE,PIECE_SIZE), Image.BILINEAR))
                cx = int((c+0.5)*GRID_SIZE/cols)
                cy = int((r+0.5)*GRID_SIZE/rows)
                pieces.append({
                    "id": len(pieces), "image": img,
                    "gx": c*GRID_SIZE//cols, "gy": r*GRID_SIZE//rows,
                    "center": (x1+x2)//2, "placed": False,
                    "mask": np.ones((PIECE_SIZE,PIECE_SIZE),dtype=np.uint8)*255,
                })
        random.shuffle(pieces)
        return pieces

    def _extract_context(self):
        """Run context model on all pieces to get Z_global + piece_ctx."""
        piece_tensors = []
        for p in self.pieces:
            # Scramble rotation (agent must figure out correct rotation)
            angle = random.choice([0, 45, 90, 135, 180, 225, 270, 315])
            img   = rotate_image(p["image"], angle)
            t     = image_to_tensor(img)
            piece_tensors.append(t)

        pieces_batch = torch.stack(piece_tensors).unsqueeze(0).to(self.device)
        with torch.no_grad():
            Z_global, piece_ctx, piece_emb = self.context_model(pieces_batch)

        self.Z_global   = Z_global.squeeze(0).cpu().numpy()   # (256,)
        if not self.use_context:
            self.Z_global = np.zeros_like(self.Z_global)
        self.piece_ctx  = piece_ctx.squeeze(0).cpu().numpy()  # (N, 256)
        self.piece_embs = piece_emb.squeeze(0).cpu().numpy()  # (N, 256)

        # Colour gradients per piece
        self.piece_colours = np.array([
            colour_gradient(p["image"]) for p in self.pieces
        ])  # (N, 6)

    def _build_obs(self, selected_piece_idx=0):
        graph_vec = self.graph.to_vector(MAX_PIECES)

        # Pad piece context to MAX_PIECES
        n = len(self.pieces)
        piece_ctx_pad = np.zeros((n, EMBED_DIM), dtype=np.float32)
        piece_ctx_pad[:n] = self.piece_ctx

        # Pad colour gradients
        colour_pad = np.zeros((n, 6), dtype=np.float32)
        colour_pad[:n] = self.piece_colours

        obs = np.concatenate([
            self.Z_global,                          # (256,)
            graph_vec,                              # (N*4+G^2,)
            piece_ctx_pad.flatten(),                # (N*256,)
            colour_pad.flatten(),                   # (N*6,)
            np.array([selected_piece_idx / max(n,1)], dtype=np.float32),
        ])
        return obs.astype(np.float32)

    def _final_pixel_reward(self):
        """
        Pixel similarity reward computed ONLY at episode end.
        Compares reconstruction to reference image.
        """
        H, W = self.reference.shape[:2]
        recon = np.zeros_like(self.reference)
        cw    = W // GRID_SIZE
        ch    = H // GRID_SIZE

        for pid, info in self.graph.placed.items():
            x1 = info["gx"] * cw
            y1 = info["gy"] * ch
            x2 = min(x1+cw, W)
            y2 = min(y1+ch, H)
            patch = np.array(Image.fromarray(info["image"]).resize(
                (x2-x1, y2-y1), Image.BILINEAR
            ))
            recon[y1:y2, x1:x2] = patch

        ref_f   = self.reference.astype(np.float32) / 255.0
        recon_f = recon.astype(np.float32) / 255.0
        mse     = np.mean((ref_f - recon_f) ** 2)
        return float(np.exp(-mse * 8.0))

    def get_action_masks(self):
        """
        Returns flat boolean mask for MaskablePPO.
        True = action is valid.
        First n_pieces entries = piece selection mask
        Next N_PLACEMENTS entries = placement mask
        """
        # Piece mask: True = not yet placed
        piece_mask = np.array([
            i not in self.placed_ids
            for i in range(self.n_pieces)
        ], dtype=bool)

        # Placement mask: True = cell not occupied
        placement_mask = np.ones(N_PLACEMENTS, dtype=bool)
        if self.graph is not None:
            for gy in range(GRID_SIZE):
                for gx in range(GRID_SIZE):
                    if self.graph.occupancy[gy, gx] > 0.5:
                        for rot in range(N_ROT_BINS):
                            idx = rot * GRID_SIZE * GRID_SIZE + gy * GRID_SIZE + gx
                            placement_mask[idx] = False

        return np.concatenate([piece_mask, placement_mask])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        path           = random.choice(self.image_paths)
        self.reference = load_image(path, self.img_size)
        self.pieces    = self._cut_pieces(self.reference, path)
        self.graph     = GraphState(len(self.pieces), GRID_SIZE)
        self.steps     = 0
        self.placed_ids = set()

        self._extract_context()
        obs = self._build_obs(0)
        return obs, {}

    def step(self, action):
        self.steps += 1
        piece_idx    = int(action[0]) % len(self.pieces)
        place_action = int(action[1])

        # Decode placement action
        n_cells  = GRID_SIZE * GRID_SIZE
        rot_bin  = place_action % N_ROT_BINS
        cell_idx = place_action // N_ROT_BINS
        gx       = cell_idx % GRID_SIZE
        gy       = cell_idx // GRID_SIZE
        angle    = rot_bin * (360 // N_ROT_BINS)

        reward = 0.0
        info   = {}

        # Penalty for selecting already-placed piece
        if piece_idx in self.placed_ids:
            obs = self._build_obs(piece_idx)
            return obs, -0.3, False, self.steps >= len(self.pieces)*5, {
                "error": "already_placed"
            }

        # Penalty for placing in occupied cell
        if self.graph.occupancy[gy, gx] > 0.5:
            reward -= 0.2

        piece    = self.pieces[piece_idx]
        prev_n   = self.graph.n_placed

        # Apply rotation to piece image
        rot_img  = rotate_image(piece["image"], angle)
        rot_img  = np.array(Image.fromarray(rot_img).resize(
            (PIECE_SIZE, PIECE_SIZE), Image.BILINEAR
        ))

        # Compute adjacency reward (edge compatibility)
        adj_reward = self.graph.compute_adjacency_reward(
            piece_idx, gx, gy, rot_img
        )

        # Compute colour continuity reward
        H, W  = self.reference.shape[:2]
        cw    = W // GRID_SIZE
        ch    = H // GRID_SIZE
        rx1,ry1 = gx*cw, gy*ch
        rx2,ry2 = min(rx1+cw,W), min(ry1+ch,H)
        ref_patch = np.array(Image.fromarray(
            self.reference[ry1:ry2, rx1:rx2]
        ).resize((PIECE_SIZE,PIECE_SIZE), Image.BILINEAR))

        piece_grad = colour_gradient(rot_img)
        ref_grad   = colour_gradient(ref_patch)
        colour_reward = float(np.exp(
            -np.mean((piece_grad - ref_grad)**2) * 5.0
        ))

        # Progress reward
        self.graph.place(piece_idx, gx, gy, rot_bin, rot_img)
        self.placed_ids.add(piece_idx)
        progress = self.graph.n_placed / len(self.pieces)

        # Position accuracy reward — how close to correct cell?
        true_gx = piece.get("gx", -1)
        true_gy = piece.get("gy", -1)
        if true_gx >= 0:
            cell_dist = abs(gx - true_gx) + abs(gy - true_gy)
            max_dist  = GRID_SIZE * 2  # maximum possible Manhattan distance
            position_reward = 1.0 - (cell_dist / max_dist)
            # Bonus for exact correct placement
            if cell_dist == 0:
                position_reward += 0.5
        else:
            position_reward = 0.0

        # Combined step reward — position signal dominates
        reward = (
            0.3 * position_reward
            + 0.3 * adj_reward
            + 0.2 * colour_reward
            + 0.2 * (progress - prev_n/len(self.pieces))
        )

        terminated = len(self.placed_ids) >= len(self.pieces)
        truncated  = self.steps >= len(self.pieces) * 5

        # Final pixel reward ONLY at episode end
        if terminated:
            final_sim = self._final_pixel_reward()
            reward   += final_sim
            info["final_pixel_similarity"] = final_sim

        info.update({
            "adj_reward":    adj_reward,
            "colour_reward": colour_reward,
            "progress":      progress,
            "placed":        len(self.placed_ids),
            "total":         len(self.pieces),
            "piece_id":  piece_idx,
            "pred_gx":   gx,
            "pred_gy":   gy,
            "pred_rot":  rot_bin,
            "true_gx":   self.pieces[piece_idx].get("gx", -1),
            "true_gy":   self.pieces[piece_idx].get("gy", -1),
            "true_rot":  self.pieces[piece_idx].get("true_rot", 0),
        })

        obs = self._build_obs(piece_idx)
        return obs, float(reward), terminated, truncated, info
