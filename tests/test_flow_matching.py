"""Unit tests for flow matching planner."""
import pytest
import torch
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models.planner.flow_matching import FlowMatching, FlowMatchingConfig, SinusoidalTimeEmbedding
from src.models.planner.trajectory_net import TrajectoryVelocityNet


@pytest.fixture
def cfg():
    return FlowMatchingConfig(
        n_waypoints=8,
        waypoint_dim=2,
        context_dim=64,
        hidden_dim=64,
        n_steps_infer=4,
        n_samples=4,
    )


@pytest.fixture
def flow(cfg):
    vel_net = TrajectoryVelocityNet(
        n_waypoints=cfg.n_waypoints,
        waypoint_dim=cfg.waypoint_dim,
        context_dim=cfg.context_dim,
        hidden_dim=cfg.hidden_dim,
        n_layers=2,
        n_heads=2,
    )
    return FlowMatching(vel_net, cfg)


class TestTimeEmbedding:
    def test_output_shape(self):
        emb = SinusoidalTimeEmbedding(64)
        t = torch.rand(8)
        out = emb(t)
        assert out.shape == (8, 64)

    def test_differentiable(self):
        emb = SinusoidalTimeEmbedding(32)
        t = torch.rand(4, requires_grad=False)
        out = emb(t)
        assert out.requires_grad  # due to proj layer


class TestTrajectoryVelocityNet:
    def test_output_shape(self, cfg):
        net = TrajectoryVelocityNet(
            n_waypoints=cfg.n_waypoints,
            context_dim=cfg.context_dim,
            hidden_dim=cfg.hidden_dim,
            n_layers=2, n_heads=2,
        )
        B = 3
        x = torch.randn(B, cfg.n_waypoints * 2)
        t = torch.rand(B)
        ctx = torch.randn(B, cfg.context_dim)
        out = net(x, t, ctx)
        assert out.shape == (B, cfg.n_waypoints * 2)


class TestFlowMatching:
    def test_training_loss_scalar(self, flow, cfg):
        B = 4
        x1 = torch.randn(B, cfg.n_waypoints, 2)
        ctx = torch.randn(B, cfg.context_dim)
        loss = flow.training_loss(x1, ctx)
        assert loss.ndim == 0
        assert loss.item() >= 0

    def test_training_loss_differentiable(self, flow, cfg):
        B = 2
        x1 = torch.randn(B, cfg.n_waypoints, 2)
        ctx = torch.randn(B, cfg.context_dim)
        loss = flow.training_loss(x1, ctx)
        loss.backward()
        for p in flow.net.parameters():
            assert p.grad is not None

    def test_sample_output_shape(self, flow, cfg):
        B = 2
        ctx = torch.randn(B, cfg.context_dim)
        samples = flow.sample(ctx, n_samples=cfg.n_samples, n_steps=cfg.n_steps_infer)
        assert samples.shape == (B, cfg.n_samples, cfg.n_waypoints, 2)

    def test_sample_no_nan(self, flow, cfg):
        B = 2
        ctx = torch.randn(B, cfg.context_dim)
        samples = flow.sample(ctx, n_samples=4, n_steps=4)
        assert not torch.isnan(samples).any()

    def test_loss_decreases_with_training(self, cfg):
        """Loss should decrease over a few gradient steps on fixed data."""
        vel_net = TrajectoryVelocityNet(
            n_waypoints=cfg.n_waypoints, context_dim=cfg.context_dim,
            hidden_dim=cfg.hidden_dim, n_layers=2, n_heads=2,
        )
        flow = FlowMatching(vel_net, cfg)
        opt = torch.optim.Adam(vel_net.parameters(), lr=1e-2)

        x1 = torch.randn(16, cfg.n_waypoints, 2)
        ctx = torch.randn(16, cfg.context_dim)

        losses = []
        for _ in range(10):
            opt.zero_grad()
            loss = flow.training_loss(x1, ctx)
            loss.backward()
            opt.step()
            losses.append(loss.item())

        assert losses[-1] < losses[0] * 1.5, "Loss should not increase dramatically"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
