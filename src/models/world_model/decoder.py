"""Observation decoder: RSSM latent (h, z) → predicted BEV + reward + terminal."""
from __future__ import annotations
import torch
import torch.nn as nn

from .rssm import RSSMState


class ObservationDecoder(nn.Module):
    """
    Predicts future BEV occupancy and ego dynamics from RSSM latent.
    Outputs:
      - bev_pred:    (B, C, H, W) predicted BEV feature map
      - reward_pred: (B, 1) predicted scene reward (safety + progress)
      - terminal:    (B, 1) predicted episode termination probability
    """

    def __init__(
        self,
        h_dim: int = 512,
        z_dim: int = 32,
        bev_channels: int = 256,
        bev_h: int = 200,
        bev_w: int = 200,
        hidden_dim: int = 256,
    ):
        super().__init__()
        latent_dim = h_dim + z_dim

        # Project latent to spatial seed
        self.seed_proj = nn.Linear(latent_dim, 64 * 25 * 25)

        # Transposed conv upsampling
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 128, 4, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.ConvTranspose2d(128, 256, 4, stride=2, padding=1),
            nn.GroupNorm(16, 256),
            nn.GELU(),
            nn.ConvTranspose2d(256, bev_channels, 4, stride=2, padding=1),
            nn.Tanh(),
        )

        # Scalar heads
        self.reward_head = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.terminal_head = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, state: RSSMState) -> dict[str, torch.Tensor]:
        lat = state.latent
        seed = self.seed_proj(lat).view(lat.shape[0], 64, 25, 25)
        bev_pred = self.decoder(seed)
        return {
            "bev": bev_pred,
            "reward": self.reward_head(lat),
            "terminal": self.terminal_head(lat),
        }


class EgoDynamicsDecoder(nn.Module):
    """
    Predict next ego state from RSSM latent.
    Output: [Δx, Δy, Δyaw, Δspeed]
    """

    def __init__(self, h_dim: int = 512, z_dim: int = 32, ego_dim: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(h_dim + z_dim, 256),
            nn.ELU(),
            nn.Linear(256, ego_dim),
        )

    def forward(self, state: RSSMState) -> torch.Tensor:
        return self.net(state.latent)
