"""
Recurrent State Space Model (RSSM) — DreamerV3-style.

Deterministic path: h_t = GRU(h_{t-1}, cat(z_{t-1}, a_{t-1}))
Stochastic path:
  Prior:     z_t ~ N(μ_p, σ_p)  where (μ_p, σ_p) = MLP(h_t)
  Posterior: z_t ~ N(μ_q, σ_q)  where (μ_q, σ_q) = MLP(cat(h_t, embed_t))

Training objective:
  L = L_recon + β * KL(posterior || prior)
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RSSMState:
    h: torch.Tensor          # deterministic hidden: (B, h_dim)
    z: torch.Tensor          # stochastic sample:    (B, z_dim)
    mean: torch.Tensor       # distribution mean:    (B, z_dim)
    log_std: torch.Tensor    # log std:              (B, z_dim)

    @property
    def latent(self) -> torch.Tensor:
        """Combined representation for downstream use."""
        return torch.cat([self.h, self.z], dim=-1)

    @property
    def dim(self) -> int:
        return self.h.shape[-1] + self.z.shape[-1]

    def detach(self) -> "RSSMState":
        return RSSMState(
            h=self.h.detach(),
            z=self.z.detach(),
            mean=self.mean.detach(),
            log_std=self.log_std.detach(),
        )


class RSSM(nn.Module):
    """
    Full RSSM implementation.

    Args:
        embed_dim:   observation embedding dim (from ObservationEncoder)
        action_dim:  ego action dim [steering, throttle, brake] or [vx, vy, yaw_rate]
        h_dim:       GRU hidden size (deterministic state)
        z_dim:       stochastic latent size
        min_std:     minimum std to prevent collapse
    """

    def __init__(
        self,
        embed_dim: int = 256,
        action_dim: int = 3,
        h_dim: int = 512,
        z_dim: int = 32,
        min_std: float = 0.1,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.h_dim = h_dim
        self.z_dim = z_dim
        self.min_std = min_std

        # GRU input: cat(z_{t-1}, a_{t-1})
        self.gru = nn.GRUCell(z_dim + action_dim, h_dim)

        # Prior: h_t → (μ_p, log_σ_p)
        self.prior_net = nn.Sequential(
            nn.Linear(h_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, z_dim * 2),
        )

        # Posterior: cat(h_t, embed_t) → (μ_q, log_σ_q)
        self.posterior_net = nn.Sequential(
            nn.Linear(h_dim + embed_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, z_dim * 2),
        )

        # Linear to project action to embed space (optional normalization)
        self.action_proj = nn.Linear(action_dim, action_dim)

    def initial_state(self, batch_size: int, device: torch.device) -> RSSMState:
        h = torch.zeros(batch_size, self.h_dim, device=device)
        z = torch.zeros(batch_size, self.z_dim, device=device)
        mean = torch.zeros_like(z)
        log_std = torch.zeros_like(z)
        return RSSMState(h=h, z=z, mean=mean, log_std=log_std)

    def imagine_step(
        self,
        prev_state: RSSMState,
        action: torch.Tensor,          # (B, action_dim)
    ) -> RSSMState:
        """One step of the prior (no observation). Used for planning roll-outs."""
        gru_input = torch.cat([prev_state.z, self.action_proj(action)], dim=-1)
        h = self.gru(gru_input, prev_state.h)
        mean, log_std = self.prior_net(h).chunk(2, dim=-1)
        std = F.softplus(log_std) + self.min_std
        z = mean + std * torch.randn_like(mean)
        return RSSMState(h=h, z=z, mean=mean, log_std=torch.log(std))

    def observe_step(
        self,
        prev_state: RSSMState,
        action: torch.Tensor,          # (B, action_dim)
        embed: torch.Tensor,           # (B, embed_dim) from encoder
    ) -> tuple[RSSMState, RSSMState]:
        """One step with observation. Returns (prior_state, posterior_state)."""
        gru_input = torch.cat([prev_state.z, self.action_proj(action)], dim=-1)
        h = self.gru(gru_input, prev_state.h)

        # Prior (no observation)
        p_mean, p_log_std = self.prior_net(h).chunk(2, dim=-1)
        p_std = F.softplus(p_log_std) + self.min_std
        prior = RSSMState(
            h=h, z=p_mean + p_std * torch.randn_like(p_mean),
            mean=p_mean, log_std=torch.log(p_std),
        )

        # Posterior (with observation)
        q_mean, q_log_std = self.posterior_net(torch.cat([h, embed], dim=-1)).chunk(2, dim=-1)
        q_std = F.softplus(q_log_std) + self.min_std
        post = RSSMState(
            h=h, z=q_mean + q_std * torch.randn_like(q_mean),
            mean=q_mean, log_std=torch.log(q_std),
        )
        return prior, post

    def observe_sequence(
        self,
        embeds: torch.Tensor,          # (B, T, embed_dim)
        actions: torch.Tensor,         # (B, T, action_dim)
        init_state: Optional[RSSMState] = None,
    ) -> tuple[list[RSSMState], list[RSSMState]]:
        """Process a full sequence. Returns lists of (prior, posterior) states."""
        B, T, _ = embeds.shape
        state = init_state or self.initial_state(B, embeds.device)
        priors, posteriors = [], []

        for t in range(T):
            prior, post = self.observe_step(state, actions[:, t], embeds[:, t])
            priors.append(prior)
            posteriors.append(post)
            state = post  # condition on posterior during training

        return priors, posteriors

    def imagine_sequence(
        self,
        init_state: RSSMState,
        actions: torch.Tensor,         # (B, T, action_dim)
    ) -> list[RSSMState]:
        """Roll out prior only (no observations). Used for planning."""
        state = init_state
        states = []
        for t in range(actions.shape[1]):
            state = self.imagine_step(state, actions[:, t])
            states.append(state)
        return states

    @staticmethod
    def kl_loss(
        prior: RSSMState,
        posterior: RSSMState,
        free_bits: float = 1.0,
    ) -> torch.Tensor:
        """
        KL(posterior || prior) — averaged over batch.
        free_bits: minimum KL to allow (prevents posterior collapse).
        """
        p_mean, p_log_std = prior.mean, prior.log_std
        q_mean, q_log_std = posterior.mean, posterior.log_std

        p_var = p_log_std.exp().pow(2)
        q_var = q_log_std.exp().pow(2)

        kl = (
            p_log_std - q_log_std
            + (q_var + (q_mean - p_mean).pow(2)) / (2 * p_var)
            - 0.5
        )
        return kl.clamp(min=free_bits).mean()

    @staticmethod
    def kl_loss_sequence(
        priors: list[RSSMState],
        posteriors: list[RSSMState],
        free_bits: float = 1.0,
    ) -> torch.Tensor:
        kls = [RSSM.kl_loss(p, q, free_bits) for p, q in zip(priors, posteriors)]
        return torch.stack(kls).mean()
