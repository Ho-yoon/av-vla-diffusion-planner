"""
Rectified Flow (Flow Matching) for trajectory planning.

Core idea:
  - Training data: x_1 ~ p_data (real trajectories), x_0 ~ N(0, I)
  - Interpolant:   x_t = (1 - t) * x_0 + t * x_1
  - Target velocity: u_t(x_t) = x_1 - x_0
  - Learn:          v_θ(x_t, t, ctx) ≈ u_t
  - Loss:           E[||v_θ(x_t, t, ctx) - (x_1 - x_0)||²]

Inference (ODE integration, Euler method):
  x_0 ~ N(0, I)
  for t in [0, 1) with step dt:
      x_{t+dt} = x_t + dt * v_θ(x_t, t, ctx)
  trajectory = x_1
"""
from __future__ import annotations
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class FlowMatchingConfig:
    n_waypoints: int = 12
    waypoint_dim: int = 2          # (x, y) per waypoint
    n_steps_train: int = 1         # FM uses single loss per sample (not iterative like DDPM)
    n_steps_infer: int = 10        # ODE Euler steps at inference
    context_dim: int = 256         # RSSM latent + VLA embedding combined dim
    hidden_dim: int = 512
    time_embed_dim: int = 64
    n_samples: int = 16            # trajectory samples per scene (for multi-modal output)
    # Kinematic constraints
    max_speed: float = 15.0        # m/s
    max_accel: float = 4.0         # m/s²
    dt: float = 0.5                # seconds per waypoint step


class SinusoidalTimeEmbedding(nn.Module):
    """Encodes scalar t ∈ [0, 1] to a learned embedding."""

    def __init__(self, dim: int):
        super().__init__()
        assert dim % 2 == 0
        self.dim = dim
        freqs = torch.exp(-torch.arange(dim // 2) * (8.0 / (dim // 2)))
        self.register_buffer("freqs", freqs)
        self.proj = nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(), nn.Linear(dim * 2, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """t: (B,) or scalar → (B, dim)"""
        t = t.view(-1, 1).float()
        emb = torch.cat([torch.sin(t * self.freqs), torch.cos(t * self.freqs)], dim=-1)
        return self.proj(emb)


class FlowMatching(nn.Module):
    """
    Rectified flow training and inference engine.
    Wraps the velocity field network (TrajectoryVelocityNet).
    """

    def __init__(self, velocity_net: nn.Module, cfg: FlowMatchingConfig):
        super().__init__()
        self.net = velocity_net
        self.cfg = cfg
        self.traj_dim = cfg.n_waypoints * cfg.waypoint_dim

    def training_loss(
        self,
        x_1: torch.Tensor,       # (B, n_wp, 2) ground truth trajectory
        context: torch.Tensor,   # (B, context_dim)
    ) -> torch.Tensor:
        """
        Sample t uniformly, interpolate, predict velocity, compute MSE.
        This is the complete rectified flow training objective.
        """
        B = x_1.shape[0]
        x_1_flat = x_1.view(B, -1)                             # (B, traj_dim)
        x_0 = torch.randn_like(x_1_flat)                       # (B, traj_dim)

        t = torch.rand(B, device=x_1.device)                   # (B,)
        t_expand = t.view(B, 1)
        x_t = (1 - t_expand) * x_0 + t_expand * x_1_flat      # (B, traj_dim)

        target = x_1_flat - x_0                                 # target velocity

        pred_vel = self.net(x_t, t, context)                    # (B, traj_dim)
        return F.mse_loss(pred_vel, target)

    @torch.no_grad()
    def sample(
        self,
        context: torch.Tensor,    # (B, context_dim)
        n_samples: int = 1,
        n_steps: int = 10,
        guidance_scale: float = 1.0,
    ) -> torch.Tensor:
        """
        ODE integration from x_0 ~ N(0,I) to trajectory.
        Returns: (B, n_samples, n_wp, 2)
        """
        B = context.shape[0]
        cfg = self.cfg

        # Expand context for n_samples
        ctx = context.unsqueeze(1).expand(B, n_samples, -1).reshape(B * n_samples, -1)
        x = torch.randn(B * n_samples, self.traj_dim, device=context.device)

        dt = 1.0 / n_steps
        ts = torch.linspace(0, 1 - dt, n_steps, device=context.device)

        for t_val in ts:
            t = torch.full((B * n_samples,), t_val, device=context.device)
            vel = self.net(x, t, ctx)
            if guidance_scale != 1.0:
                # Classifier-free guidance: condition on null context (zeros)
                null_ctx = torch.zeros_like(ctx)
                vel_uncond = self.net(x, t, null_ctx)
                vel = vel_uncond + guidance_scale * (vel - vel_uncond)
            x = x + dt * vel

        traj = x.view(B, n_samples, cfg.n_waypoints, cfg.waypoint_dim)
        return traj

    @torch.no_grad()
    def best_trajectory(
        self,
        context: torch.Tensor,
        scorer_fn,                  # callable: (B, n_samples, n_wp, 2) → (B, n_samples)
        n_samples: int = 16,
        n_steps: int = 10,
    ) -> torch.Tensor:
        """
        Sample n_samples trajectories, score them, return best per batch element.
        scorer_fn: your safety/comfort scoring function.
        """
        trajs = self.sample(context, n_samples=n_samples, n_steps=n_steps)
        scores = scorer_fn(trajs)                               # (B, n_samples)
        best_idx = scores.argmax(dim=-1)                        # (B,)
        best = trajs[torch.arange(trajs.shape[0]), best_idx]   # (B, n_wp, 2)
        return best
