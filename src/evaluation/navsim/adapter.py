"""
NAVSIM Adapter — bridges our model to NAVSIM's evaluation protocol.

NAVSIM uses nuPlan sensor data and expects:
  - Input: NavsimAgentInput (multi-view cameras, ego state, route)
  - Output: Trajectory (list of EgoState waypoints at 0.5s intervals)

This adapter:
  1. Converts NavsimAgentInput → our VLAInput + BEV tensors
  2. Runs VisionEncoder → WorldModel → VLABase → FlowMatchingPlanner
  3. Converts our trajectory output → NAVSIM submission format

Data requirement: nuPlan dataset (see docs/navsim_setup.md)
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING
import numpy as np
import torch

if TYPE_CHECKING:
    from ..navsim.metrics import NavsimMetrics


@dataclass
class NavsimAgentInput:
    """
    Simplified mirror of navsim.common.dataclasses.AgentInput.
    Replace with the real class when nuplan-devkit is installed.
    """
    cameras: dict[str, np.ndarray]        # {"CAM_F0": (H, W, 3), ...}
    ego_statuses: list[dict]               # [{"x":, "y":, "yaw":, "speed":}, ...]
    route_info: dict                       # {"goal": [x, y], "distance": float}
    map_name: str = "us-nv-las-vegas"


@dataclass
class NavsimSubmission:
    """
    Trajectory submission format for NAVSIM leaderboard.
    Waypoints at 0.5s intervals for 4s horizon = 8 waypoints.
    """
    token: str
    waypoints: np.ndarray   # (8, 2) [x, y] in ego frame
    speeds: np.ndarray      # (8,) m/s


class NavsimAdapter:
    """
    Plug-in adapter: wraps our VLA+WorldModel+Planner pipeline
    for NAVSIM evaluation.

    Usage:
        adapter = NavsimAdapter(vision_enc, world_model, vla, planner)
        submission = adapter.run(navsim_input, token="abc123")
        metrics = adapter.evaluate(submission, ground_truth)
    """

    def __init__(
        self,
        vision_encoder,
        world_model,
        vla,
        planner,
        n_waypoints: int = 8,
        dt: float = 0.5,
        device: str = "cpu",
    ):
        self.vision_enc = vision_encoder
        self.world_model = world_model
        self.vla = vla
        self.planner = planner
        self.n_waypoints = n_waypoints
        self.dt = dt
        self.device = torch.device(device)

        self._prev_rssm_state = None

    def run(self, agent_input: NavsimAgentInput, token: str = "") -> NavsimSubmission:
        """Full inference pipeline: sensor input → trajectory submission."""
        images, ego, intrinsics, extrinsics = self._preprocess(agent_input)

        # Vision → BEV
        with torch.no_grad():
            bev = self.vision_enc(images, intrinsics, extrinsics)

        # World model encode
        ego_t = torch.tensor(
            [agent_input.ego_statuses[-1][k] for k in ("x", "y", "yaw", "speed")],
            dtype=torch.float32, device=self.device,
        ).unsqueeze(0)

        rssm_state = self.world_model.encode_current(
            bev, ego_t, self._prev_rssm_state
        )
        self._prev_rssm_state = rssm_state.detach()

        # VLA reasoning
        from ..vla.base import VLAInput
        ego_hist = self._build_ego_history(agent_input)
        vla_input = VLAInput(
            images=images.squeeze(0),
            ego_history=ego_hist,
            instruction=f"Navigate to goal at {agent_input.route_info.get('goal', [0,0])}",
            world_latent=rssm_state.latent,
        )
        vla_output = self.vla.reason(vla_input)

        # Plan
        plan_result = self.planner.plan(rssm_state, vla_output,
                                        n_samples=16, n_steps=10)
        traj = plan_result["trajectory"].squeeze(0).cpu().numpy()  # (n_wp, 2)

        # Resample to NAVSIM 8-waypoint format at 0.5s intervals
        waypoints = self._resample_trajectory(traj)
        speeds = self._estimate_speeds(waypoints)

        return NavsimSubmission(token=token, waypoints=waypoints, speeds=speeds)

    def reset(self):
        """Reset RSSM state between scenarios."""
        self._prev_rssm_state = None

    def _preprocess(self, agent_input: NavsimAgentInput):
        """Convert NavsimAgentInput to model tensors."""
        cam_frames = []
        for cam_name in sorted(agent_input.cameras.keys()):
            img = agent_input.cameras[cam_name].astype(np.float32) / 255.0
            t = torch.from_numpy(img.transpose(2, 0, 1))  # (3, H, W)
            cam_frames.append(t)

        if not cam_frames:
            cam_frames = [torch.zeros(3, 224, 400)]

        images = torch.stack(cam_frames, dim=0).unsqueeze(0).to(self.device)  # (1, N, 3, H, W)
        N = images.shape[1]
        intrinsics = torch.eye(3).unsqueeze(0).unsqueeze(0).expand(1, N, -1, -1).to(self.device)
        extrinsics = torch.eye(4).unsqueeze(0).unsqueeze(0).expand(1, N, -1, -1).to(self.device)

        ego = torch.zeros(1, 4, device=self.device)
        if agent_input.ego_statuses:
            s = agent_input.ego_statuses[-1]
            ego[0] = torch.tensor([s.get("x", 0), s.get("y", 0),
                                   s.get("yaw", 0), s.get("speed", 0)])

        return images, ego, intrinsics, extrinsics

    def _build_ego_history(self, agent_input: NavsimAgentInput) -> torch.Tensor:
        history = []
        for s in agent_input.ego_statuses[-5:]:
            history.append([s.get("x", 0), s.get("y", 0), s.get("yaw", 0), s.get("speed", 0)])
        while len(history) < 5:
            history.insert(0, history[0] if history else [0, 0, 0, 0])
        return torch.tensor(history, dtype=torch.float32, device=self.device)

    def _resample_trajectory(self, traj: np.ndarray, n_out: int = 8) -> np.ndarray:
        """Linearly resample trajectory to n_out waypoints."""
        t_in = np.linspace(0, 1, len(traj))
        t_out = np.linspace(0, 1, n_out)
        return np.stack([np.interp(t_out, t_in, traj[:, i]) for i in range(2)], axis=-1)

    def _estimate_speeds(self, waypoints: np.ndarray) -> np.ndarray:
        dists = np.linalg.norm(np.diff(waypoints, axis=0), axis=-1)
        speeds = dists / self.dt
        return np.append(speeds, speeds[-1])
