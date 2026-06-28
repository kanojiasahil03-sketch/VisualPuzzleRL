"""
context/set_transformer.py

Set Transformer — extracts global puzzle context Z_global
from a set of piece embeddings.

Input:  set of piece embeddings {e_1, e_2, ..., e_n} (order invariant)
Output: Z_global (256-dim) — latent puzzle context

What Z_global captures:
  - what type of puzzle is this? (landscape, portrait, abstract)
  - implicit spatial layout (which colours dominate where)
  - relationships between pieces (clustering of similar regions)
  - global structural prior for RL agent

Key property: PERMUTATION INVARIANT
  The output is the same regardless of piece ordering.
  This is critical — pieces are scattered randomly on table.

Architecture:
  Multi-head Attention Pooling (MAP)
  Learned seed vectors attend over piece embeddings
  → aggregates set into fixed-size context vector

Reference:
  Lee et al. "Set Transformer" (ICML 2019)
  Adapted and simplified for puzzle assembly task.

IMPORTANT: Z_global is used by RL agent.
           Reference image is NOT used here.
           Context comes purely from piece embeddings.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadAttention(nn.Module):
    """Standard multi-head attention."""

    def __init__(self, dim, heads=4, dropout=0.0):
        super().__init__()
        assert dim % heads == 0
        self.heads    = heads
        self.head_dim = dim // heads
        self.scale    = self.head_dim ** -0.5

        self.to_q   = nn.Linear(dim, dim, bias=False)
        self.to_k   = nn.Linear(dim, dim, bias=False)
        self.to_v   = nn.Linear(dim, dim, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, q, k, v, mask=None):
        B, Nq, C = q.shape
        Nk = k.shape[1]

        q = self.to_q(q).reshape(B, Nq, self.heads, self.head_dim).permute(0,2,1,3)
        k = self.to_k(k).reshape(B, Nk, self.heads, self.head_dim).permute(0,2,1,3)
        v = self.to_v(v).reshape(B, Nk, self.heads, self.head_dim).permute(0,2,1,3)

        attn = torch.einsum("bhid,bhjd->bhij", q, k) * self.scale
        if mask is not None:
            attn = attn.masked_fill(mask, float("-inf"))
        attn = F.softmax(attn, dim=-1)

        out = torch.einsum("bhij,bhjd->bhid", attn, v)
        out = out.permute(0,2,1,3).reshape(B, Nq, C)
        return self.to_out(out)


class SAB(nn.Module):
    """Set Attention Block — self-attention over piece set."""

    def __init__(self, dim, heads=4, dropout=0.0):
        super().__init__()
        self.attn  = MultiHeadAttention(dim, heads, dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff    = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x, mask=None):
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x), mask)
        x = x + self.ff(self.norm2(x))
        return x


class PMA(nn.Module):
    """
    Pooling by Multi-head Attention.
    Aggregates variable-size piece set into fixed-size output.
    k learned seed vectors attend over the piece set.
    """

    def __init__(self, dim, heads=4, k=4):
        super().__init__()
        self.seeds = nn.Parameter(torch.randn(1, k, dim))
        self.attn  = MultiHeadAttention(dim, heads)
        self.norm  = nn.LayerNorm(dim)
        self.ff    = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.ReLU(inplace=True),
            nn.Linear(dim * 2, dim),
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x, mask=None):
        B = x.shape[0]
        seeds = self.seeds.expand(B, -1, -1)
        out   = self.attn(self.norm(seeds), self.norm(x), self.norm(x), mask)
        out   = out + self.ff(self.norm2(out))
        return out  # (B, k, dim)


class SetTransformer(nn.Module):
    """
    Full Set Transformer for global puzzle context extraction.

    Input:
      piece_embeddings: (B, N, 256) — N piece embeddings per puzzle
      mask: (B, N) bool — True for padding positions (variable N)

    Output:
      Z_global: (B, 256) — global context vector
      piece_ctx: (B, N, 256) — contextualised piece embeddings
                               (each piece embedding enriched by global context)

    Permutation invariant — order of pieces does not matter.
    """

    def __init__(self, embed_dim=256, heads=4, n_sab=2, n_seeds=4, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim

        # Input projection (in case piece encoder dim differs)
        self.input_proj = nn.Linear(embed_dim, embed_dim)

        # Stack of Set Attention Blocks
        self.sabs = nn.ModuleList([
            SAB(embed_dim, heads, dropout)
            for _ in range(n_sab)
        ])

        # Pooling by Multi-head Attention → fixed-size output
        self.pma = PMA(embed_dim, heads, k=n_seeds)

        # Final projection from k seeds → single Z_global
        self.output_proj = nn.Sequential(
            nn.Linear(embed_dim * n_seeds, embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, embed_dim),
        )

        # Piece context projection
        # After SAB, piece embeddings are enriched with global context
        self.piece_ctx_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, piece_embeddings, mask=None):
        """
        piece_embeddings: (B, N, 256)
        mask: (B, N) bool — True = padding (ignored in attention)

        Returns:
          Z_global:  (B, 256) L2-normalised global context
          piece_ctx: (B, N, 256) contextualised piece embeddings
        """
        B, N, D = piece_embeddings.shape

        x = self.input_proj(piece_embeddings)  # (B, N, 256)

        # Build attention mask from padding mask
        attn_mask = None
        if mask is not None:
            # mask: (B, N) → (B, 1, 1, N) for broadcasting
            attn_mask = mask.unsqueeze(1).unsqueeze(2)

        # Self-attention over piece set
        for sab in self.sabs:
            x = sab(x, attn_mask)  # (B, N, 256)

        piece_ctx = self.piece_ctx_proj(x)  # (B, N, 256) enriched

        # Pool to fixed-size
        pooled = self.pma(x, attn_mask)     # (B, n_seeds, 256)
        pooled = pooled.flatten(1)           # (B, n_seeds*256)

        Z_global = self.output_proj(pooled)  # (B, 256)
        Z_global = F.normalize(Z_global, dim=-1)

        return Z_global, piece_ctx


class ContextModel(nn.Module):
    """
    Full context extraction pipeline:
      piece images → PieceEncoder → embeddings → SetTransformer → Z_global

    This is the complete "perception → context" pipeline.
    Used at the start of each episode.
    Updated after each placement (reconstruction updated).

    IMPORTANT:
      No reference image used here.
      Context comes purely from piece visual features.
    """

    def __init__(self, piece_encoder, embed_dim=256):
        super().__init__()
        self.piece_encoder = piece_encoder
        self.set_transformer = SetTransformer(embed_dim)

    def forward(self, pieces, mask=None):
        """
        pieces: (B, N, 3, 64, 64) — batch of piece image sets
        mask:   (B, N) bool — True = padding

        Returns:
          Z_global:  (B, 256)
          piece_ctx: (B, N, 256)
          piece_emb: (B, N, 256) raw piece embeddings (before set transformer)
        """
        B, N, C, H, W = pieces.shape

        # Encode each piece independently
        pieces_flat = pieces.reshape(B*N, C, H, W)
        embs_flat   = self.piece_encoder(pieces_flat)  # (B*N, 256)
        piece_emb   = embs_flat.reshape(B, N, -1)      # (B, N, 256)

        # Extract global context via Set Transformer
        Z_global, piece_ctx = self.set_transformer(piece_emb, mask)

        return Z_global, piece_ctx, piece_emb

    @torch.no_grad()
    def extract_context(self, piece_images_list, device="cpu"):
        """
        Convenience method for inference.
        piece_images_list: list of (N_i, 3, 64, 64) tensors (variable N)

        Returns:
          Z_global: (1, 256) context embedding
          piece_ctx: (1, N, 256) contextualised embeddings
        """
        # Pad to same length
        max_n  = max(p.shape[0] for p in piece_images_list)
        padded = []
        masks  = []
        for p in piece_images_list:
            n  = p.shape[0]
            pad = torch.zeros(max_n - n, *p.shape[1:])
            padded.append(torch.cat([p, pad], dim=0))
            mask = torch.zeros(max_n, dtype=torch.bool)
            mask[n:] = True
            masks.append(mask)

        pieces = torch.stack(padded).to(device)  # (B, max_n, 3, 64, 64)
        mask   = torch.stack(masks).to(device)   # (B, max_n)

        self.eval()
        Z_global, piece_ctx, _ = self.forward(pieces, mask)
        return Z_global, piece_ctx
