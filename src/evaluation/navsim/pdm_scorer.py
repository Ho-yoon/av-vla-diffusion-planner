"""
PDM Scorer — wraps the NAVSIM metrics into a differentiable-friendly scorer
for use in best_trajectory selection and reward shaping.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn

from .metrics import compute_pdms, NavsimMetrics


class PDMScorer:
    """
    Scores a batch of sampled trajectories using NAVSIM PDMS metrics.
    Used as the scorer_fn in FlowMatchingPlanner.best_trajectory().

    This is a non-differentiable scorer (numpy-based).
    For differentiable scoring, see PDMScorerDiff below.
    """

    def __init__(self, dt: float = 0.1):
        self.dt = dt

    def __call__(
        self,
        trajs: torch.Tensor,    # (B, n_samples, n_wp, 2)
        scene_info: list[dict], # list of B scene dicts (obstacles, goal, etc.)
    ) -> torch.Tensor:
        """Returns scores (B, n_samples) — higher is better."""
        B, S, T, _ = trajs.shape
        scores = torch.zeros(B, S)

        for b in range(B):
            info = scene_info[b] if b < len(scene_info) else {}
            goal = np.array(info.get("goal", [50.0, 0.0]))
            planned_dist = float(info.get("planned_distance", 50.0))
            obs_polygons = info.get("obstacle_polygons", [[] for _ in range(T)])
            obs_trajs = info.get("obstacle_trajs", [])
            drivable = info.get("drivable_mask", None)

            for s in range(S):
                traj_np = trajs[b, s].cpu().numpy()  # (T, 2)
                vel = np.diff(traj_np, axis=0) / self.dt
                vel = np.vstack([vel, vel[-1:]])       # pad to (T, 2)

                metrics = compute_pdms(
                    trajectory=traj_np,
                    ego_velocities=vel,
                    goal_position=goal,
                    planned_distance=planned_dist,
                    obstacle_polygons=obs_polygons,
                    obstacle_trajs=obs_trajs,
                    drivable_mask=drivable,
                    dt=self.dt,
                )
                scores[b, s] = metrics.pdms

        return scores

    def score_single(self, traj: np.ndarray, scene_info: dict) -> NavsimMetrics:
        """Score a single trajectory for logging/analysis."""
        vel = np.diff(traj, axis=0) / self.dt
        vel = np.vstack([vel, vel[-1:]])
        return compute_pdms(
            trajectory=traj,
            ego_velocities=vel,
            goal_position=np.array(scene_info.get("goal", [50.0, 0.0])),
            planned_distance=float(scene_info.get("planned_distance", 50.0)),
            obstacle_polygons=scene_info.get("obstacle_polygons", []),
            obstacle_trajs=scene_info.get("obstacle_trajs", []),
            dt=self.dt,
        )


class PDMScorerDiff(nn.Module):
    """
    Differentiable approximation of PDMS for end-to-end training.
    Uses soft constraints instead of hard collision checks.
    """

    def __init__(self, dt: float = 0.1, safety_radius: float = 2.0):
        super().__init__()
        self.dt = dt
        self.safety_radius = safety_radius

    def forward(
        self,
        trajs: torch.Tensor,              # (B, n_wp, 2)
        goal: torch.Tensor,               # (B, 2)
        obstacle_positions: torch.Tensor, # (B, N_obs, 2) — obstacle centers
    ) -> torch.Tensor:
        """Returns differentiable PDMS approximation scalar loss."""
        # Progress reward
        progress = -torch.norm(trajs[:, -1] - goal, dim=-1).mean()

        # Collision penalty (soft)
        if obstacle_positions.shape[1] > 0:
            diff = trajs.unsqueeze(2) - obstacle_positions.unsqueeze(1)  # (B, T, N, 2)
            dists = diff.norm(dim=-1)                                      # (B, T, N)
            collision_penalty = torch.relu(self.safety_radius - dists).pow(2).mean()
        else:
            collision_penalty = torch.tensor(0.0, device=trajs.device)

        # Comfort: penalize high jerk
        vel = torch.diff(trajs, dim=1) / self.dt                # (B, T-1, 2)
        accel = torch.diff(vel, dim=1) / self.dt if vel.shape[1] > 1 \
                else torch.zeros_like(vel[:, :1])
        jerk = torch.diff(accel, dim=1) / self.dt if accel.shape[1] > 1 \
               else torch.zeros_like(accel[:, :1])
        comfort_penalty = jerk.norm(dim=-1).mean()

        return progress - 2.0 * collision_penalty - 0.1 * comfort_penalty
