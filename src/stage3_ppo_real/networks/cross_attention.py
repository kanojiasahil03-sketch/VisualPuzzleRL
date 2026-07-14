"""
networks/cross_attention.py

Spatial cross-attention module shared across all three PPO agents.

Learns correspondences between piece features and reference features
purely from reward signal. No hand-crafted matching. No template
matching. No ORB. No SIFT.

The attention mechanism discovers:
  - which region of reference matches the current piece
  - how strongly each reference location relates to the piece
  - spatial context for placement decisions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialCrossAttention(nn.Module):
    """
    Cross-attention between two spatial feature maps.

    Query source attends over key/value source.
    Returns attended context vector.

    Example usage in PPO-2:
        piece features (8x8)  = query source
        reference features (16x16) = key/value source
        → agent learns where in reference the piece belongs

    Everything learned from raw pixels + PPO reward.
    No hand-crafted correspondence.
    """

    def __init__(self, dim=64, heads=4, dropout=0.0):
        super().__init__()
        assert dim % heads == 0, f"dim {dim} must be divisible by heads {heads}"
        self.heads   = heads
        self.head_dim = dim // heads
        self.scale   = self.head_dim ** -0.5

        self.to_q    = nn.Linear(dim, dim, bias=False)
        self.to_k    = nn.Linear(dim, dim, bias=False)
        self.to_v    = nn.Linear(dim, dim, bias=False)
        self.to_out  = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, query_feat, kv_feat):
        """
        query_feat: (B, C, Hq, Wq) spatial feature map (query source)
        kv_feat:    (B, C, Hk, Wk) spatial feature map (key/value source)

        Returns: (B, Hq*Wq*C) attended context, flattened
        """
        B, C, Hq, Wq = query_feat.shape
        _, _, Hk, Wk = kv_feat.shape

        # Flatten spatial dims → sequence
        q = query_feat.flatten(2).permute(0, 2, 1)   # (B, Hq*Wq, C)
        k = kv_feat.flatten(2).permute(0, 2, 1)      # (B, Hk*Wk, C)
        v = kv_feat.flatten(2).permute(0, 2, 1)      # (B, Hk*Wk, C)

        # Project to Q, K, V
        q = self.to_q(q)   # (B, Hq*Wq, C)
        k = self.to_k(k)   # (B, Hk*Wk, C)
        v = self.to_v(v)   # (B, Hk*Wk, C)

        # Multi-head split
        q = q.reshape(B, -1, self.heads, self.head_dim).permute(0,2,1,3)
        k = k.reshape(B, -1, self.heads, self.head_dim).permute(0,2,1,3)
        v = v.reshape(B, -1, self.heads, self.head_dim).permute(0,2,1,3)

        # Attention weights
        attn = torch.einsum('bhid,bhjd->bhij', q, k) * self.scale
        attn = F.softmax(attn, dim=-1)

        # Attend
        out = torch.einsum('bhij,bhjd->bhid', attn, v)
        out = out.permute(0,2,1,3).reshape(B, -1, C)
        out = self.to_out(out)   # (B, Hq*Wq, C)

        return out.flatten(1)    # (B, Hq*Wq*C)


class SelfAttention(nn.Module):
    """
    Self-attention over a set of piece embeddings.
    Used in PPO-1 to reason about relationships between pieces.
    Learns which pieces are contextually related purely from reward.
    """

    def __init__(self, dim=64, heads=4, dropout=0.0):
        super().__init__()
        self.heads    = heads
        self.head_dim = dim // heads
        self.scale    = self.head_dim ** -0.5

        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        """
        x: (B, N, C) — N piece embeddings, each C-dim
        Returns: (B, N, C) — attended piece embeddings
        """
        B, N, C = x.shape
        x = self.norm(x)

        qkv = self.to_qkv(x).reshape(B, N, 3, self.heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = torch.einsum('bhid,bhjd->bhij', q, k) * self.scale
        attn = F.softmax(attn, dim=-1)

        out = torch.einsum('bhij,bhjd->bhid', attn, v)
        out = out.permute(0,2,1,3).reshape(B, N, C)
        return self.to_out(out)
