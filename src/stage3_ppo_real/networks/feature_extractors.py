"""
networks/feature_extractors.py

Stable Baselines 3 feature extractor wrappers for all three PPO agents.
Each wraps the CNN + attention into the SB3 BaseFeaturesExtractor interface.

These are the "brains" of each agent — everything is learned from raw pixels.
No hand-crafted features anywhere in this file.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from networks.cnn_encoder import CNNEncoder
from networks.cross_attention import SpatialCrossAttention, SelfAttention


# Image sizes (must match environment definitions)
PIECE_SIZE   = 64
REF_SIZE     = 128
GRID_W       = 16
GRID_H       = 16
MAX_PIECES   = 100
N_ROT_BINS   = 12


# ─────────────────────────────────────────
# PPO-3 Feature Extractor — Rotation Agent
# ─────────────────────────────────────────

class PPO3Extractor(BaseFeaturesExtractor):
    """
    Feature extractor for PPO-3 rotation agent.

    Inputs (concatenated flat obs):
        piece crop:      64x64x3
        reference patch: 64x64x3
        recon patch:     64x64x3

    Architecture:
        Three CNN encoders (piece, ref, recon)
        → spatial feature maps 8x8x64 each
        Cross-attention: piece ↔ reference
        Cross-attention: piece ↔ reconstruction
        FC → 256-dim feature vector

    Output: 256-dim float vector → SB3 actor/critic heads
    """

    def __init__(self, observation_space, features_dim=256):
        super().__init__(observation_space, features_dim)

        # Three independent CNN encoders
        # (not shared — piece, ref patch, recon patch are different in nature)
        self.piece_enc = CNNEncoder(3, 64)   # 64x64 → 8x8x64
        self.ref_enc   = CNNEncoder(3, 64)   # 64x64 → 8x8x64
        self.recon_enc = CNNEncoder(3, 64)   # 64x64 → 8x8x64

        # Cross-attention: piece attends over reference patch
        self.attn_piece_ref   = SpatialCrossAttention(dim=64, heads=4)
        # Cross-attention: piece attends over reconstruction patch
        self.attn_piece_recon = SpatialCrossAttention(dim=64, heads=4)

        # 8x8x64 = 4096 per attention output, two outputs concatenated
        feat_in = 4096 + 4096

        self.fc = nn.Sequential(
            nn.Linear(feat_in, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, features_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, obs):
        B = obs.shape[0]
        sz = PIECE_SIZE * PIECE_SIZE * 3

        piece_img = obs[:, :sz      ].reshape(B, 3, PIECE_SIZE, PIECE_SIZE)
        ref_img   = obs[:, sz:2*sz  ].reshape(B, 3, PIECE_SIZE, PIECE_SIZE)
        recon_img = obs[:, 2*sz:3*sz].reshape(B, 3, PIECE_SIZE, PIECE_SIZE)

        # Encode all three — CNN learns own features from pixels
        pf  = self.piece_enc(piece_img)
        rf  = self.ref_enc(ref_img)
        rcf = self.recon_enc(recon_img)

        # Cross-attention — learns correspondence from reward
        ctx_ref   = self.attn_piece_ref(pf, rf)     # (B, 4096)
        ctx_recon = self.attn_piece_recon(pf, rcf)  # (B, 4096)

        combined = torch.cat([ctx_ref, ctx_recon], dim=1)
        return self.fc(combined)


# ─────────────────────────────────────────
# PPO-2 Feature Extractor — Placement Agent
# ─────────────────────────────────────────

class PPO2Extractor(BaseFeaturesExtractor):
    """
    Feature extractor for PPO-2 placement agent.

    Inputs (concatenated flat obs):
        piece crop:      64x64x3
        reference:       128x128x3
        reconstruction:  128x128x3
        occupancy grid:  16x16 binary (flattened to 256)

    Architecture:
        Piece CNN: 64x64 → 8x8x64
        Ref CNN:   128x128 → 16x16x64
        Recon CNN: 128x128 → 16x16x64
        Cross-attention: piece (8x8) ↔ reference (16x16)
            → finds where in reference piece belongs
        Cross-attention: piece (8x8) ↔ reconstruction (16x16)
            → finds gap in reconstruction to fill
        Occupancy embedding: 256 → 64
        FC → 256-dim feature vector
    """

    def __init__(self, observation_space, features_dim=256):
        super().__init__(observation_space, features_dim)

        self.piece_enc = CNNEncoder(3, 64)   # 64x64   → 8x8x64
        self.ref_enc   = CNNEncoder(3, 64)   # 128x128 → 16x16x64
        self.recon_enc = CNNEncoder(3, 64)   # 128x128 → 16x16x64

        # piece (8x8) queries reference (16x16)
        self.attn_piece_ref   = SpatialCrossAttention(dim=64, heads=4)
        # piece (8x8) queries reconstruction (16x16)
        self.attn_piece_recon = SpatialCrossAttention(dim=64, heads=4)

        # Occupancy grid — binary 16x16 = 256 values
        self.occ_embed = nn.Sequential(
            nn.Linear(GRID_W * GRID_H, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
        )

        # 8x8x64 + 8x8x64 + 64 = 4096 + 4096 + 64 = 8256
        feat_in = 4096 + 4096 + 64

        self.fc = nn.Sequential(
            nn.Linear(feat_in, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, features_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, obs):
        B = obs.shape[0]
        sz_piece = PIECE_SIZE * PIECE_SIZE * 3
        sz_ref   = REF_SIZE   * REF_SIZE   * 3
        sz_recon = REF_SIZE   * REF_SIZE   * 3
        sz_occ   = GRID_W     * GRID_H

        piece_img = obs[:, :sz_piece].reshape(B, 3, PIECE_SIZE, PIECE_SIZE)
        ref_img   = obs[:, sz_piece:sz_piece+sz_ref].reshape(B, 3, REF_SIZE, REF_SIZE)
        recon_img = obs[:, sz_piece+sz_ref:sz_piece+sz_ref+sz_recon].reshape(
                        B, 3, REF_SIZE, REF_SIZE)
        occ       = obs[:, -sz_occ:]

        pf  = self.piece_enc(piece_img)    # (B, 64, 8,  8)
        rf  = self.ref_enc(ref_img)        # (B, 64, 16, 16)
        rcf = self.recon_enc(recon_img)    # (B, 64, 16, 16)

        ctx_ref   = self.attn_piece_ref(pf, rf)      # (B, 4096)
        ctx_recon = self.attn_piece_recon(pf, rcf)   # (B, 4096)
        occ_feat  = self.occ_embed(occ)               # (B, 64)

        combined = torch.cat([ctx_ref, ctx_recon, occ_feat], dim=1)
        return self.fc(combined)


# ─────────────────────────────────────────
# PPO-1 Feature Extractor — Selector Agent
# ─────────────────────────────────────────

class PPO1Extractor(BaseFeaturesExtractor):
    """
    Feature extractor for PPO-1 selector agent.

    Inputs (concatenated flat obs):
        all piece crops: MAX_PIECES x 64x64x3 (zero-padded)
        reference:       128x128x3
        reconstruction:  128x128x3

    Architecture:
        Shared piece CNN encodes each piece independently
        Self-attention across piece set (learns piece relationships)
        Max-pool across pieces (permutation invariant)
        Cross-attention: piece set ↔ reference
        Cross-attention: piece set ↔ reconstruction
        FC → 256-dim feature vector

    Key design:
        Max-pool makes selector invariant to piece ordering
        Self-attention lets pieces "communicate" with each other
        Cross-attention finds which pieces match uncovered regions
    """

    def __init__(self, observation_space, features_dim=256):
        super().__init__(observation_space, features_dim)

        # Shared CNN — same weights for all pieces
        # Encourages learning a universal piece representation
        self.piece_enc = CNNEncoder(3, 64)   # 64x64 → 8x8x64
        self.ref_enc   = CNNEncoder(3, 64)   # 128x128 → 16x16x64
        self.recon_enc = CNNEncoder(3, 64)   # 128x128 → 16x16x64

        # Project piece spatial features to vector for set operations
        # 8x8x64 = 4096 → 64
        self.piece_proj = nn.Sequential(
            nn.Linear(4096, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
        )

        # Self-attention across piece set
        # Learns which pieces are related (e.g. adjacent in puzzle)
        self.piece_self_attn = SelfAttention(dim=64, heads=4)

        # Cross-attention: pooled piece set ↔ reference
        # Finds which pieces have uncovered matching regions
        self.attn_set_ref   = SpatialCrossAttention(dim=64, heads=4)
        # Cross-attention: pooled piece set ↔ reconstruction gaps
        self.attn_set_recon = SpatialCrossAttention(dim=64, heads=4)

        # After max-pool: 64-dim
        # After cross-attn with ref (16x16): 16x16x64 = 16384 → too large
        # Use average-pool on reference features first
        self.ref_pool   = nn.AdaptiveAvgPool2d((4, 4))   # 16x16 → 4x4
        self.recon_pool = nn.AdaptiveAvgPool2d((4, 4))

        # 4x4x64 = 1024 per cross-attn output
        # piece set pool: 64
        # two cross-attn: 1024 + 1024
        feat_in = 64 + 1024 + 1024

        self.fc = nn.Sequential(
            nn.Linear(feat_in, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, features_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, obs):
        B = obs.shape[0]
        sz_pieces = MAX_PIECES * PIECE_SIZE * PIECE_SIZE * 3
        sz_ref    = REF_SIZE * REF_SIZE * 3
        sz_recon  = REF_SIZE * REF_SIZE * 3

        pieces_flat = obs[:, :sz_pieces]
        ref_flat    = obs[:, sz_pieces:sz_pieces+sz_ref]
        recon_flat  = obs[:, sz_pieces+sz_ref:]

        # Encode reference and reconstruction
        ref_img   = ref_flat.reshape(B, 3, REF_SIZE, REF_SIZE)
        recon_img = recon_flat.reshape(B, 3, REF_SIZE, REF_SIZE)
        rf  = self.ref_enc(ref_img)      # (B, 64, 16, 16)
        rcf = self.recon_enc(recon_img)  # (B, 64, 16, 16)

        # Pool reference/recon features to manageable size
        rf_small  = self.ref_pool(rf)    # (B, 64, 4, 4)
        rcf_small = self.recon_pool(rcf) # (B, 64, 4, 4)

        # Encode all pieces with shared CNN
        pieces_img = pieces_flat.reshape(B * MAX_PIECES, 3, PIECE_SIZE, PIECE_SIZE)
        pf_all = self.piece_enc(pieces_img)          # (B*MAX_PIECES, 64, 8, 8)
        pf_all = pf_all.flatten(1)                   # (B*MAX_PIECES, 4096)
        pf_all = self.piece_proj(pf_all)             # (B*MAX_PIECES, 64)
        pf_all = pf_all.reshape(B, MAX_PIECES, 64)   # (B, MAX_PIECES, 64)

        # Self-attention across pieces — pieces reason about each other
        pf_attn = self.piece_self_attn(pf_all)       # (B, MAX_PIECES, 64)

        # Max-pool across piece set — permutation invariant
        pf_pool, _ = pf_attn.max(dim=1)              # (B, 64)

        # Expand pooled features to spatial for cross-attention
        # (B, 64) → (B, 64, 1, 1) → expand to match rf_small spatial
        pf_spatial = pf_pool.reshape(B, 64, 1, 1).expand(-1, -1, 4, 4)

        # Cross-attention: piece set ↔ reference
        ctx_ref   = self.attn_set_ref(pf_spatial, rf_small)    # (B, 4*4*64=1024)
        ctx_recon = self.attn_set_recon(pf_spatial, rcf_small) # (B, 1024)

        combined = torch.cat([pf_pool, ctx_ref, ctx_recon], dim=1)
        return self.fc(combined)
