"""
Velocity field network v_θ(x_t, t, context) for rectified flow.
Architecture: Transformer-based (better than UNet for 1D sequences).
"""
from __future__ import annotations
import torch
import torch.nn as nn
from .flow_matching import SinusoidalTimeEmbedding


class TrajectoryTransformerBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int = 4, ff_mult: int = 4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * ff_mult),
            nn.GELU(),
            nn.Linear(dim * ff_mult, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x), need_weights=False)[0]
        x = x + self.ff(self.norm2(x))
        return x


class TrajectoryVelocityNet(nn.Module):
    """
    v_θ(x_t, t, context) — the velocity field for rectified flow.

    Input:
      x_t:     (B, n_wp * 2) noisy trajectory at time t
      t:       (B,) flow time in [0, 1]
      context: (B, context_dim) — RSSM latent + VLA embedding

    Output:
      velocity: (B, n_wp * 2)

    Design:
      - Reshape x_t to (B, n_wp, 2) token sequence
      - Embed each waypoint with linear projection
      - Add sinusoidal time embedding (broadcast)
      - Add context embedding (cross-attention or concat)
      - Stack Transformer blocks
      - Linear head → velocity
    """

    def __init__(
        self,
        n_waypoints: int = 12,
        waypoint_dim: int = 2,
        context_dim: int = 256,
        hidden_dim: int = 256,
        time_embed_dim: int = 64,
        n_layers: int = 4,
        n_heads: int = 4,
    ):
        super().__init__()
        self.n_wp = n_waypoints
        self.wp_dim = waypoint_dim
        self.traj_dim = n_waypoints * waypoint_dim

        # Waypoint token embedding
        self.wp_embed = nn.Linear(waypoint_dim, hidden_dim)

        # Time embedding
        self.time_embed = SinusoidalTimeEmbedding(time_embed_dim)
        self.time_proj = nn.Linear(time_embed_dim, hidden_dim)

        # Context embedding (from RSSM + VLA)
        self.ctx_proj = nn.Linear(context_dim, hidden_dim)

        # Positional encoding (learned)
        self.pos_embed = nn.Parameter(torch.randn(1, n_waypoints + 1, hidden_dim) * 0.02)

        # Transformer
        self.layers = nn.ModuleList([
            TrajectoryTransformerBlock(hidden_dim, n_heads) for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(hidden_dim)

        # Velocity head
        self.head = nn.Linear(hidden_dim, waypoint_dim)

    def forward(
        self,
        x_t: torch.Tensor,       # (B, n_wp * 2)
        t: torch.Tensor,          # (B,)
        context: torch.Tensor,    # (B, context_dim)
    ) -> torch.Tensor:
        B = x_t.shape[0]
        wp = x_t.view(B, self.n_wp, self.wp_dim)     # (B, n_wp, 2)

        # Waypoint tokens
        tokens = self.wp_embed(wp)                    # (B, n_wp, D)

        # Context token (prepended as first token)
        ctx_token = self.ctx_proj(context).unsqueeze(1)  # (B, 1, D)
        tokens = torch.cat([ctx_token, tokens], dim=1)   # (B, n_wp+1, D)

        # Time embedding added to all tokens
        t_emb = self.time_proj(self.time_embed(t)).unsqueeze(1)  # (B, 1, D)
        tokens = tokens + t_emb

        # Positional encoding
        tokens = tokens + self.pos_embed[:, :tokens.shape[1]]

        for layer in self.layers:
            tokens = layer(tokens)

        tokens = self.norm(tokens)
        wp_tokens = tokens[:, 1:]                     # drop context token: (B, n_wp, D)
        velocity = self.head(wp_tokens)               # (B, n_wp, 2)
        return velocity.view(B, self.traj_dim)
