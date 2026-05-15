"""Observation encoder: BEV feature map → fixed-size embedding for RSSM."""
from __future__ import annotations
import torch
import torch.nn as nn


class ObservationEncoder(nn.Module):
    """
    BEV feature map (B, C, H, W) → embed (B, embed_dim).
    Input is the output of VisionEncoder.
    Also accepts concatenated auxiliary inputs (ego state, map features).
    """

    def __init__(
        self,
        bev_channels: int = 256,
        bev_h: int = 200,
        bev_w: int = 200,
        ego_dim: int = 4,       # [x, y, yaw, speed]
        embed_dim: int = 256,
        use_pooling: str = "gap",  # gap | flatten | attn
    ):
        super().__init__()
        self.use_pooling = use_pooling

        # Spatial feature extraction
        self.spatial_net = nn.Sequential(
            nn.Conv2d(bev_channels, 128, 3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, 128, 3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, 64, 3, stride=2, padding=1),
            nn.GroupNorm(4, 64),
            nn.GELU(),
        )

        if use_pooling == "gap":
            self.pool = nn.AdaptiveAvgPool2d(1)
            spatial_out = 64
        elif use_pooling == "flatten":
            spatial_out = 64 * (bev_h // 8) * (bev_w // 8)
            self.pool = nn.Flatten()
        else:
            raise ValueError(f"Unknown pooling: {use_pooling}")

        self.ego_proj = nn.Linear(ego_dim, 32)
        self.out_proj = nn.Sequential(
            nn.Linear(spatial_out + 32, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

    def forward(self, bev: torch.Tensor, ego: torch.Tensor) -> torch.Tensor:
        """
        bev: (B, C, H, W)
        ego: (B, ego_dim) — current ego state
        Returns: (B, embed_dim)
        """
        x = self.spatial_net(bev)
        if self.use_pooling == "gap":
            x = self.pool(x).view(x.shape[0], -1)
        else:
            x = self.pool(x)

        e = self.ego_proj(ego)
        return self.out_proj(torch.cat([x, e], dim=-1))
