"""Minimal AV VLA + RSSM + flow-planner smoke run.

Run from the repository root:

    python3 examples/quick_start.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.navsim.metrics import compute_pdms
from src.models.planner import FlowMatching, FlowMatchingConfig, TrajectoryVelocityNet
from src.models.vla.base import VLABase, VLAInput, VLAOutput
from src.models.world_model.rssm import RSSM


class QuickStartVLA(VLABase):
    """Deterministic local VLA stub for offline quick-start runs."""

    def reason(self, vla_input: VLAInput) -> VLAOutput:
        reasoning = "Clear lane ahead; keep a smooth forward trajectory."
        return VLAOutput(
            reasoning=reasoning,
            guidance_embedding=self.encode_reasoning_to_embedding(reasoning),
            command="follow_lane",
            confidence=0.92,
            risk_level=0,
        )

    def encode_reasoning_to_embedding(self, reasoning: str) -> torch.Tensor:
        emb = torch.zeros(self.reasoning_dim)
        encoded = reasoning.encode("utf-8")
        for i, value in enumerate(encoded[: self.reasoning_dim]):
            emb[i] = value / 255.0
        return emb


def main() -> None:
    torch.manual_seed(7)
    device = torch.device("cpu")

    rssm = RSSM(embed_dim=16, action_dim=3, h_dim=32, z_dim=8).to(device)
    state = rssm.initial_state(batch_size=1, device=device)
    action = torch.tensor([[0.0, 0.4, 0.0]], device=device)
    embed = torch.randn(1, 16, device=device)
    _, posterior = rssm.observe_step(state, action, embed)

    vla = QuickStartVLA(reasoning_dim=24)
    vla_out = vla.reason(
        VLAInput(
            images=torch.zeros(1, 3, 64, 64),
            ego_history=torch.zeros(4, 4),
            world_latent=posterior.latent.squeeze(0),
        )
    )

    context = torch.cat(
        [posterior.latent, vla_out.guidance_embedding.unsqueeze(0)],
        dim=-1,
    )
    cfg = FlowMatchingConfig(
        n_waypoints=6,
        context_dim=context.shape[-1],
        hidden_dim=48,
        time_embed_dim=32,
        n_steps_infer=4,
    )
    net = TrajectoryVelocityNet(
        n_waypoints=cfg.n_waypoints,
        context_dim=cfg.context_dim,
        hidden_dim=cfg.hidden_dim,
        time_embed_dim=cfg.time_embed_dim,
        n_layers=1,
        n_heads=2,
    )
    planner = FlowMatching(net, cfg)
    samples = planner.sample(context, n_samples=3, n_steps=cfg.n_steps_infer)

    trajectory = samples[0, 0].detach().numpy()
    velocities = torch.diff(samples[0, 0], dim=0, prepend=samples[0, 0, :1]).numpy()
    metrics = compute_pdms(
        trajectory=trajectory,
        ego_velocities=velocities,
        goal_position=trajectory[-1],
        planned_distance=max(float(torch.linalg.norm(samples[0, 0, -1]).item()), 1e-3),
        obstacle_polygons=[[] for _ in range(cfg.n_waypoints)],
        obstacle_trajs=[],
    )

    print("rssm latent:", tuple(posterior.latent.shape))
    print("vla command:", vla_out.command, "confidence:", vla_out.confidence)
    print("trajectory samples:", tuple(samples.shape))
    print("first trajectory endpoint:", trajectory[-1].round(3).tolist())
    print("metrics:", metrics)


if __name__ == "__main__":
    main()
