#!/usr/bin/env python3
"""Train flow matching trajectory planner."""
import argparse
from pathlib import Path
import sys
import yaml

import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class SyntheticPlannerDataset(Dataset):
    """Synthetic driving trajectories for planner training."""

    def __init__(self, n: int = 2000, n_wp: int = 12, context_dim: int = 256):
        self.context = torch.randn(n, context_dim) * 0.5

        # Generate realistic-ish trajectories (straight + curves)
        t = torch.linspace(0, 5.0, n_wp)
        angles = torch.randn(n) * 0.3
        self.trajs = torch.stack([
            t.unsqueeze(0).expand(n, -1),
            (angles.unsqueeze(1) * t.unsqueeze(0)).sin() * 2.0
        ], dim=-1)
        # Add noise
        self.trajs = self.trajs + torch.randn_like(self.trajs) * 0.1

    def __len__(self): return len(self.context)
    def __getitem__(self, idx): return self.context[idx], self.trajs[idx]


def train(cfg: dict):
    from src.models.planner import FlowMatchingConfig, TrajectoryVelocityNet, FlowMatching

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_wp = cfg.get("n_waypoints", 12)
    context_dim = cfg.get("context_dim", 256)
    hidden_dim = cfg.get("hidden_dim", 256)

    flow_cfg = FlowMatchingConfig(
        n_waypoints=n_wp,
        context_dim=context_dim,
        hidden_dim=hidden_dim,
        n_steps_infer=cfg.get("n_steps_infer", 10),
    )

    vel_net = TrajectoryVelocityNet(
        n_waypoints=n_wp,
        context_dim=context_dim,
        hidden_dim=hidden_dim,
        n_layers=cfg.get("n_layers", 4),
    ).to(device)

    flow = FlowMatching(vel_net, flow_cfg)

    optimizer = torch.optim.AdamW(
        vel_net.parameters(),
        lr=cfg.get("lr", 1e-3),
        weight_decay=1e-4,
    )

    dataset = SyntheticPlannerDataset(
        n=cfg.get("n_samples", 2000), n_wp=n_wp, context_dim=context_dim
    )
    loader = DataLoader(dataset, batch_size=cfg.get("batch_size", 64), shuffle=True)

    output_dir = Path(cfg.get("output_dir", "outputs"))
    output_dir.mkdir(exist_ok=True)
    best_loss = float("inf")

    for epoch in range(cfg.get("epochs", 50)):
        vel_net.train()
        losses = []
        for ctx, traj in loader:
            ctx, traj = ctx.to(device), traj.to(device)
            optimizer.zero_grad()
            loss = flow.training_loss(traj, ctx)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        mean_loss = sum(losses) / len(losses)
        if epoch % 5 == 0:
            print(f"Epoch {epoch+1:3d} | FM loss={mean_loss:.5f}")

        if mean_loss < best_loss:
            best_loss = mean_loss
            torch.save(vel_net.state_dict(), output_dir / "planner_best.pt")

    print(f"Done. Best flow matching loss: {best_loss:.5f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train/planner.yaml")
    args = parser.parse_args()
    cfg = {}
    if Path(args.config).exists():
        with open(args.config) as f:
            cfg = yaml.safe_load(f) or {}
    train(cfg)


if __name__ == "__main__":
    main()
