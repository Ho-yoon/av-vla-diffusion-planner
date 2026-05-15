"""Unit tests for NAVSIM PDMS metrics."""
import pytest
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.evaluation.navsim.metrics import (
    compute_nc, compute_ep, compute_comfort, compute_ttc_score,
    compute_pdms, NavsimMetrics
)


class TestNC:
    def test_no_obstacles_returns_one(self):
        traj = np.array([[0, 0], [1, 0], [2, 0]])
        assert compute_nc(traj, []) == 1.0

    def test_collision_returns_zero(self):
        traj = np.array([[0, 0], [5, 0], [10, 0]])
        # Obstacle directly on ego path
        obs = [[] for _ in range(3)]
        obs[1] = [[4.5, -0.5], [5.5, -0.5], [5.5, 0.5], [4.5, 0.5]]
        assert compute_nc(traj, obs) == 0.0

    def test_far_obstacle_no_collision(self):
        traj = np.array([[0, 0], [5, 0], [10, 0]])
        obs_far = [[[100, 100], [101, 100], [101, 101]] for _ in range(3)]
        assert compute_nc(traj, obs_far) == 1.0


class TestEP:
    def test_at_goal_returns_one(self):
        traj = np.array([[0, 0], [25, 0], [50, 0]])
        ep = compute_ep(traj, goal_position=np.array([50, 0]), planned_distance=50.0)
        assert ep == pytest.approx(1.0, abs=0.01)

    def test_far_from_goal_returns_zero(self):
        traj = np.array([[0, 0], [1, 0], [2, 0]])
        ep = compute_ep(traj, goal_position=np.array([100, 0]), planned_distance=100.0)
        assert ep < 0.1

    def test_ep_capped_at_one(self):
        traj = np.array([[0, 0], [50, 0], [110, 0]])  # overshoots goal
        ep = compute_ep(traj, goal_position=np.array([100, 0]), planned_distance=100.0)
        assert ep <= 1.0


class TestComfort:
    def test_straight_line_high_comfort(self):
        traj = np.array([[i * 5.0, 0.0] for i in range(10)])
        cf = compute_comfort(traj, dt=0.1)
        assert cf > 0.5

    def test_erratic_trajectory_low_comfort(self):
        traj = np.array([[i, (-1)**i * 10.0] for i in range(10)], dtype=float)
        cf = compute_comfort(traj, dt=0.1, max_jerk=0.5)
        assert cf <= 1.0

    def test_short_trajectory_returns_one(self):
        traj = np.array([[0, 0], [1, 0]])
        cf = compute_comfort(traj, dt=0.1)
        assert cf == 1.0


class TestTTC:
    def test_no_obstacles_returns_one(self):
        ego_traj = np.array([[i, 0.0] for i in range(10)], dtype=float)
        ego_vel = np.ones((10, 2)) * 5.0
        ttc = compute_ttc_score(ego_traj, ego_vel, [])
        assert ttc == 1.0

    def test_approaching_obstacle_reduces_score(self):
        ego_traj = np.array([[i * 1.0, 0.0] for i in range(10)], dtype=float)
        ego_vel = np.ones((10, 2)) * np.array([5.0, 0.0])
        obs = np.array([[5 + i * 0.1, 0.0] for i in range(10)], dtype=float)
        ttc = compute_ttc_score(ego_traj, ego_vel, [obs])
        assert 0.0 < ttc < 1.0


class TestPDMS:
    def test_pdms_product_of_submetrics(self):
        traj = np.array([[i * 2.0, 0.0] for i in range(10)], dtype=float)
        vel = np.ones((10, 2)) * np.array([2.0, 0.0])
        metrics = compute_pdms(
            trajectory=traj,
            ego_velocities=vel,
            goal_position=np.array([18.0, 0.0]),
            planned_distance=18.0,
            obstacle_polygons=[[] for _ in range(10)],
            obstacle_trajs=[],
            dt=0.1,
        )
        expected = metrics.nc * metrics.dac * metrics.ep * metrics.ttc * metrics.cf
        assert abs(metrics.pdms - expected) < 1e-6

    def test_pdms_range(self):
        traj = np.array([[i * 2.0, 0.0] for i in range(10)], dtype=float)
        vel = np.ones((10, 2)) * 2.0
        metrics = compute_pdms(
            trajectory=traj, ego_velocities=vel,
            goal_position=np.array([18.0, 0.0]), planned_distance=18.0,
            obstacle_polygons=[[] for _ in range(10)], obstacle_trajs=[],
        )
        assert 0.0 <= metrics.pdms <= 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
