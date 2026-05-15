"""Training losses for all three model components."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


def world_model_loss(
    bev_pred: torch.Tensor,    # (B, T, C, H, W)
    bev_target: torch.Tensor,  # (B, T, C, H, W)
    ego_pred: torch.Tensor,    # (B, T, ego_dim)
    ego_target: torch.Tensor,  # (B, T, ego_dim)
    kl: torch.Tensor,          # scalar
    kl_beta: float = 1.0,
) -> dict[str, torch.Tensor]:
    recon = F.mse_loss(bev_pred, bev_target)
    ego_l = F.mse_loss(ego_pred, ego_target)
    total = recon + ego_l + kl_beta * kl
    return {"total": total, "recon": recon, "ego": ego_l, "kl": kl}


def flow_matching_loss(
    pred_vel: torch.Tensor,    # (B, traj_dim)
    target_vel: torch.Tensor,  # (B, traj_dim)
) -> torch.Tensor:
    return F.mse_loss(pred_vel, target_vel)


def vla_alignment_loss(
    vla_embedding: torch.Tensor,       # (B, D) predicted
    teacher_embedding: torch.Tensor,   # (B, D) from teacher model
    temperature: float = 0.07,
) -> torch.Tensor:
    """Contrastive loss to align VLA embedding with expert demonstrations."""
    v = F.normalize(vla_embedding, dim=-1)
    t = F.normalize(teacher_embedding, dim=-1)
    logits = (v @ t.T) / temperature
    labels = torch.arange(len(v), device=v.device)
    return F.cross_entropy(logits, labels)


class TrajectoryAuxLoss(nn.Module):
    """Combined auxiliary losses for trajectory planner."""

    def __init__(
        self,
        lambda_comfort: float = 0.1,
        lambda_progress: float = 1.0,
        dt: float = 0.5,
        max_jerk: float = 5.0,
    ):
        super().__init__()
        self.lambda_comfort = lambda_comfort
        self.lambda_progress = lambda_progress
        self.dt = dt
        self.max_jerk = max_jerk

    def forward(
        self,
        pred_traj: torch.Tensor,  # (B, n_wp, 2)
        gt_traj: torch.Tensor,    # (B, n_wp, 2)
        goal: torch.Tensor,       # (B, 2)
    ) -> dict[str, torch.Tensor]:
        # L1 trajectory matching
        traj_loss = F.l1_loss(pred_traj, gt_traj)

        # Progress: endpoint close to goal
        progress_loss = torch.norm(pred_traj[:, -1] - goal, dim=-1).mean()

        # Comfort: penalize jerk
        if pred_traj.shape[1] >= 3:
            vel = torch.diff(pred_traj, dim=1) / self.dt
            accel = torch.diff(vel, dim=1) / self.dt
            if accel.shape[1] >= 2:
                jerk = torch.diff(accel, dim=1) / self.dt
                comfort_loss = jerk.norm(dim=-1).mean().clamp(max=self.max_jerk)
            else:
                comfort_loss = accel.norm(dim=-1).mean()
        else:
            comfort_loss = torch.tensor(0.0, device=pred_traj.device)

        total = traj_loss + self.lambda_progress * progress_loss + \
                self.lambda_comfort * comfort_loss

        return {
            "total": total,
            "traj": traj_loss,
            "progress": progress_loss,
            "comfort": comfort_loss,
        }
