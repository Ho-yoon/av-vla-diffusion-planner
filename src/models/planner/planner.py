"""
Full flow matching planner: combines RSSM latent + VLA embedding → trajectory.
This is the top-level module used at inference time.
"""
from __future__ import annotations
from typing import Optional, Callable
import torch
import torch.nn as nn

from .flow_matching import FlowMatching, FlowMatchingConfig
from .trajectory_net import TrajectoryVelocityNet
from ..world_model.rssm import RSSMState
from ..vla.base import VLAOutput


class ContextFusion(nn.Module):
    """Fuse RSSM latent and VLA embedding into a single context vector."""

    def __init__(self, rssm_dim: int, vla_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(rssm_dim + vla_dim, out_dim * 2),
            nn.LayerNorm(out_dim * 2),
            nn.GELU(),
            nn.Linear(out_dim * 2, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, rssm_latent: torch.Tensor, vla_emb: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([rssm_latent, vla_emb], dim=-1))


class KinematicScorer(nn.Module):
    """
    Scores sampled trajectories by kinematic feasibility + safety.
    Used in best_trajectory selection.
    """

    def __init__(self, dt: float = 0.5, max_speed: float = 15.0, max_accel: float = 4.0):
        super().__init__()
        self.dt = dt
        self.max_speed = max_speed
        self.max_accel = max_accel

    def forward(self, trajs: torch.Tensor) -> torch.Tensor:
        """
        trajs: (B, n_samples, n_wp, 2)
        Returns: scores (B, n_samples) — higher is better
        """
        B, S, T, _ = trajs.shape
        scores = torch.zeros(B, S, device=trajs.device)

        # Velocity feasibility
        diffs = trajs[:, :, 1:] - trajs[:, :, :-1]          # (B, S, T-1, 2)
        speeds = diffs.norm(dim=-1) / self.dt                 # (B, S, T-1)
        speed_penalty = (speeds - self.max_speed).clamp(min=0).mean(dim=-1)

        # Acceleration feasibility
        accels = (speeds[:, :, 1:] - speeds[:, :, :-1]) / self.dt  # (B, S, T-2)
        accel_penalty = accels.abs().clamp(min=self.max_accel).mean(dim=-1)

        # Smooth trajectories score (low jerk)
        jerk = (accels[:, :, 1:] - accels[:, :, :-1]).norm(dim=-1) if accels.shape[-1] > 1 \
               else torch.zeros(B, S, device=trajs.device)
        if jerk.dim() > 2:
            jerk = jerk.mean(dim=-1)

        scores = -speed_penalty - 0.5 * accel_penalty - 0.1 * jerk
        return scores


class FlowMatchingPlanner(nn.Module):
    """
    Top-level planner.
    Inputs at inference: RSSM posterior state + VLA output
    Output: best trajectory (B, n_wp, 2)

    Usage:
        planner = FlowMatchingPlanner(cfg)
        traj = planner.plan(rssm_state, vla_output)
    """

    def __init__(
        self,
        rssm_dim: int = 544,      # h_dim + z_dim = 512 + 32
        vla_dim: int = 512,
        cfg: Optional[FlowMatchingConfig] = None,
    ):
        super().__init__()
        cfg = cfg or FlowMatchingConfig()
        self.cfg = cfg

        self.context_fusion = ContextFusion(rssm_dim, vla_dim, cfg.context_dim)

        vel_net = TrajectoryVelocityNet(
            n_waypoints=cfg.n_waypoints,
            waypoint_dim=cfg.waypoint_dim,
            context_dim=cfg.context_dim,
            hidden_dim=cfg.hidden_dim,
            n_layers=4,
        )
        self.flow = FlowMatching(vel_net, cfg)
        self.scorer = KinematicScorer(dt=cfg.dt, max_speed=cfg.max_speed, max_accel=cfg.max_accel)

    def build_context(
        self,
        rssm_state: RSSMState,
        vla_output: VLAOutput,
    ) -> torch.Tensor:
        """Merge world model latent + VLA reasoning into planner context."""
        return self.context_fusion(rssm_state.latent, vla_output.guidance_embedding)

    def training_step(
        self,
        gt_trajectory: torch.Tensor,  # (B, n_wp, 2) ground truth
        rssm_state: RSSMState,
        vla_output: VLAOutput,
    ) -> torch.Tensor:
        context = self.build_context(rssm_state, vla_output)
        return self.flow.training_loss(gt_trajectory, context)

    @torch.no_grad()
    def plan(
        self,
        rssm_state: RSSMState,
        vla_output: VLAOutput,
        n_samples: int = 16,
        n_steps: int = 10,
        custom_scorer: Optional[Callable] = None,
    ) -> dict[str, torch.Tensor]:
        """
        Full planning pass.
        Returns dict with:
          - trajectory: (B, n_wp, 2) best trajectory
          - samples: (B, n_samples, n_wp, 2) all samples
          - context: (B, context_dim)
        """
        context = self.build_context(rssm_state, vla_output)
        samples = self.flow.sample(context, n_samples=n_samples, n_steps=n_steps)
        scorer = custom_scorer or self.scorer
        best = self.flow.best_trajectory(context, scorer, n_samples=n_samples, n_steps=n_steps)
        return {"trajectory": best, "samples": samples, "context": context}
