"""Full RSSM world model: orchestrates encoder → RSSM → decoder."""
from __future__ import annotations
from typing import Optional
import torch
import torch.nn as nn

from .rssm import RSSM, RSSMState
from .encoder import ObservationEncoder
from .decoder import ObservationDecoder, EgoDynamicsDecoder


class WorldModel(nn.Module):
    """
    Complete world model combining:
      VisionEncoder → ObservationEncoder → RSSM ↔ ObservationDecoder

    The vision encoder is kept separate so it can be shared with the VLA.
    This class takes pre-computed BEV features as input.
    """

    def __init__(
        self,
        bev_channels: int = 256,
        bev_h: int = 200,
        bev_w: int = 200,
        ego_dim: int = 4,
        action_dim: int = 3,
        embed_dim: int = 256,
        h_dim: int = 512,
        z_dim: int = 32,
        kl_beta: float = 1.0,
        free_bits: float = 1.0,
    ):
        super().__init__()
        self.kl_beta = kl_beta
        self.free_bits = free_bits

        self.encoder = ObservationEncoder(
            bev_channels=bev_channels, bev_h=bev_h, bev_w=bev_w,
            ego_dim=ego_dim, embed_dim=embed_dim,
        )
        self.rssm = RSSM(
            embed_dim=embed_dim, action_dim=action_dim,
            h_dim=h_dim, z_dim=z_dim,
        )
        self.obs_decoder = ObservationDecoder(
            h_dim=h_dim, z_dim=z_dim, bev_channels=bev_channels,
            bev_h=bev_h, bev_w=bev_w,
        )
        self.ego_decoder = EgoDynamicsDecoder(h_dim=h_dim, z_dim=z_dim, ego_dim=ego_dim)

        self.latent_dim = h_dim + z_dim

    def forward(
        self,
        bevs: torch.Tensor,       # (B, T, C, H, W)
        egos: torch.Tensor,       # (B, T, ego_dim)
        actions: torch.Tensor,    # (B, T, action_dim)
        init_state: Optional[RSSMState] = None,
    ) -> dict[str, torch.Tensor]:
        """
        Training forward pass.
        Returns losses + predictions for logging.
        """
        B, T, C, H, W = bevs.shape

        # Encode all observations
        embeds = []
        for t in range(T):
            e = self.encoder(bevs[:, t], egos[:, t])
            embeds.append(e)
        embeds = torch.stack(embeds, dim=1)  # (B, T, embed_dim)

        # RSSM sequence
        priors, posteriors = self.rssm.observe_sequence(embeds, actions, init_state)

        # Decode from posteriors
        bev_preds, rewards, terminals, ego_preds = [], [], [], []
        for post in posteriors:
            dec = self.obs_decoder(post)
            bev_preds.append(dec["bev"])
            rewards.append(dec["reward"])
            terminals.append(dec["terminal"])
            ego_preds.append(self.ego_decoder(post))

        bev_preds  = torch.stack(bev_preds, dim=1)   # (B, T, C, H, W)
        rewards    = torch.stack(rewards, dim=1)      # (B, T, 1)
        terminals  = torch.stack(terminals, dim=1)    # (B, T, 1)
        ego_preds  = torch.stack(ego_preds, dim=1)    # (B, T, ego_dim)

        # Losses
        recon_loss = nn.functional.mse_loss(bev_preds, bevs)
        ego_loss   = nn.functional.mse_loss(
            ego_preds[:, :-1], egos[:, 1:]  # predict next from current
        )
        kl_loss    = self.rssm.kl_loss_sequence(priors, posteriors, self.free_bits)
        total_loss = recon_loss + ego_loss + self.kl_beta * kl_loss

        return {
            "loss": total_loss,
            "recon_loss": recon_loss,
            "ego_loss": ego_loss,
            "kl_loss": kl_loss,
            "posteriors": posteriors,
            "priors": priors,
        }

    @torch.no_grad()
    def encode_current(
        self,
        bev: torch.Tensor,        # (B, C, H, W)
        ego: torch.Tensor,        # (B, ego_dim)
        prev_state: Optional[RSSMState] = None,
        action: Optional[torch.Tensor] = None,
    ) -> RSSMState:
        """Single-step encoding for inference."""
        if prev_state is None:
            prev_state = self.rssm.initial_state(bev.shape[0], bev.device)
        if action is None:
            action = torch.zeros(bev.shape[0], self.rssm.gru.input_size -
                                 self.rssm.z_dim, device=bev.device)
        embed = self.encoder(bev, ego)
        _, post = self.rssm.observe_step(prev_state, action, embed)
        return post

    @torch.no_grad()
    def imagine(
        self,
        init_state: RSSMState,
        actions: torch.Tensor,   # (B, T_future, action_dim)
    ) -> list[RSSMState]:
        """Roll out imagined future states given action sequence."""
        return self.rssm.imagine_sequence(init_state, actions)
