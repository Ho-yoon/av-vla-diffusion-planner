"""Waypoint action head: latent + VLA embedding → trajectory waypoints."""
from __future__ import annotations
import torch
import torch.nn as nn


class WaypointActionHead(nn.Module):
    """
    Converts (RSSM latent, VLA embedding, ego history) → initial trajectory estimate.
    This acts as a fast "reflex" predictor; the flow planner refines it stochastically.
    """

    def __init__(
        self,
        rssm_dim: int,        # h_dim + z_dim from RSSM
        vla_dim: int,         # VLAOutput.guidance_embedding dim
        ego_dim: int = 4,     # [x, y, yaw, speed]
        ego_history_len: int = 5,
        n_waypoints: int = 12,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.n_waypoints = n_waypoints

        in_dim = rssm_dim + vla_dim + ego_dim * ego_history_len

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_waypoints * 2),  # (x, y) per waypoint
        )

        # Separate speed head
        self.speed_head = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.GELU(),
            nn.Linear(64, n_waypoints),
        )

    def forward(
        self,
        rssm_latent: torch.Tensor,   # (B, rssm_dim)
        vla_embedding: torch.Tensor,  # (B, vla_dim)
        ego_history: torch.Tensor,    # (B, T, ego_dim) — will be flattened
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            waypoints: (B, n_waypoints, 2)  [x, y] in ego BEV frame
            speeds:    (B, n_waypoints)     [m/s]
        """
        B = rssm_latent.shape[0]
        ego_flat = ego_history.view(B, -1)
        x = torch.cat([rssm_latent, vla_embedding, ego_flat], dim=-1)
        wp = self.net(x).view(B, self.n_waypoints, 2)
        speeds = self.speed_head(x)
        return wp, speeds
