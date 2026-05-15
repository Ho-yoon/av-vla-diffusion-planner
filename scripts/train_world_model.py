#!/usr/bin/env python3
"""Train RSSM world model on BEV sequences."""
import argparse
from pathlib import Path
import sys
import yaml

import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class SyntheticBEVDataset(Dataset):
    """Synthetic dataset for testing world model training."""

    def __init__(self, n: int = 1000, T: int = 8, bev_ch: int = 4,
                 bev_h: int = 50, bev_w: int = 50, ego_dim: int = 4, action_dim: int = 3):
        self.n = n
        self.T = T
        self.bev = torch.randn(n, T, bev_ch, bev_h, bev_w) * 0.1
        self.ego = torch.randn(n, T, ego_dim) * 0.5
        self.actions = torch.randn(n, T, action_dim) * 0.1

    def __len__(self): return self.n

    def __getitem__(self, idx):
        return self.bev[idx], self.ego[idx], self.actions[idx]


def train(cfg: dict):
    from src.models.world_model import WorldModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    bev_ch = cfg.get("bev_channels", 4)
    bev_h = cfg.get("bev_h", 50)
    bev_w = cfg.get("bev_w", 50)

    model = WorldModel(
        bev_channels=bev_ch, bev_h=bev_h, bev_w=bev_w,
        ego_dim=cfg.get("ego_dim", 4),
        action_dim=cfg.get("action_dim", 3),
        h_dim=cfg.get("h_dim", 128),
        z_dim=cfg.get("z_dim", 16),
        kl_beta=cfg.get("kl_beta", 1.0),
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.get("lr", 3e-4))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.get("epochs", 20)
    )

    dataset = SyntheticBEVDataset(
        n=cfg.get("n_samples", 500), T=cfg.get("seq_len", 8),
        bev_ch=bev_ch, bev_h=bev_h, bev_w=bev_w,
    )
    loader = DataLoader(dataset, batch_size=cfg.get("batch_size", 4), shuffle=True)

    output_dir = Path(cfg.get("output_dir", "outputs"))
    output_dir.mkdir(exist_ok=True)
    best_loss = float("inf")

    for epoch in range(cfg.get("epochs", 20)):
        model.train()
        epoch_losses = []

        for bev, ego, actions in loader:
            bev, ego, actions = bev.to(device), ego.to(device), actions.to(device)
            optimizer.zero_grad()
            result = model(bev, ego, actions)
            result["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
            optimizer.step()
            epoch_losses.append(result["loss"].item())

        scheduler.step()
        mean_loss = sum(epoch_losses) / len(epoch_losses)

        print(f"Epoch {epoch+1:3d} | loss={mean_loss:.4f} | lr={scheduler.get_last_lr()[0]:.2e}")

        if mean_loss < best_loss:
            best_loss = mean_loss
            torch.save(model.state_dict(), output_dir / "world_model_best.pt")
            print(f"  -> Saved best world model")

    print(f"\nTraining complete. Best loss: {best_loss:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train/world_model.yaml")
    args = parser.parse_args()

    cfg = {}
    if Path(args.config).exists():
        with open(args.config) as f:
            cfg = yaml.safe_load(f) or {}

    train(cfg)


if __name__ == "__main__":
    main()
