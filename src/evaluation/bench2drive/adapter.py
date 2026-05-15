"""
Bench2Drive Adapter — bridges our model to CARLA-based Bench2Drive evaluation.

Bench2Drive runs 220 routes across Town01-10 in CARLA 0.9.15.
It follows the CARLA leaderboard format: an "agent" class with sensor_interface
and run_step() method.

This adapter:
  1. Wraps our pipeline as a CARLA leaderboard-compatible agent
  2. Converts CARLA sensor data → our model inputs
  3. Converts our trajectory → CARLA VehicleControl

Requirement: CARLA 0.9.15 Python API (see docs/bench2drive_setup.md)
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import numpy as np
import torch

from .metrics import Bench2DriveMetrics, compute_driving_score


@dataclass
class Bench2DriveResult:
    route_id: str
    town: str
    metrics: Bench2DriveMetrics
    trajectory: np.ndarray      # (T, 2) ego positions recorded during run


class CARLAControlOutput:
    """CARLA VehicleControl equivalent (decoupled from CARLA dependency)."""
    def __init__(self, steer: float = 0.0, throttle: float = 0.0, brake: float = 0.0):
        self.steer = np.clip(steer, -1.0, 1.0)
        self.throttle = np.clip(throttle, 0.0, 1.0)
        self.brake = np.clip(brake, 0.0, 1.0)
        self.hand_brake = False
        self.reverse = False

    def __repr__(self) -> str:
        return f"Control(steer={self.steer:.2f}, throttle={self.throttle:.2f}, brake={self.brake:.2f})"


class Bench2DriveAdapter:
    """
    CARLA leaderboard-compatible agent wrapping our model.

    Subclass and override _get_sensors() and run_step() when integrating
    with the actual CARLA leaderboard framework.

    Usage (standalone, no CARLA):
        adapter = Bench2DriveAdapter(vision_enc, world_model, vla, planner)
        control = adapter.run_step(sensor_data, route_waypoints, ego_state)

    Usage (with CARLA leaderboard):
        # Implement as BasicAgent subclass (see docs/bench2drive_setup.md)
    """

    # Required sensors for Bench2Drive
    SENSORS = [
        {"type": "sensor.camera.rgb",    "id": "CAM_FRONT",  "x": 1.3, "y": 0.0, "z": 2.3, "yaw": 0.0,   "width": 800, "height": 600},
        {"type": "sensor.camera.rgb",    "id": "CAM_LEFT",   "x": 1.3, "y": 0.0, "z": 2.3, "yaw": -60.0, "width": 800, "height": 600},
        {"type": "sensor.camera.rgb",    "id": "CAM_RIGHT",  "x": 1.3, "y": 0.0, "z": 2.3, "yaw": 60.0,  "width": 800, "height": 600},
        {"type": "sensor.other.imu",     "id": "IMU"},
        {"type": "sensor.other.gnss",    "id": "GNSS"},
    ]

    def __init__(
        self,
        vision_encoder,
        world_model,
        vla,
        planner,
        controller,              # PIDController or similar
        target_speed: float = 6.0,
        device: str = "cpu",
    ):
        self.vision_enc = vision_encoder
        self.world_model = world_model
        self.vla = vla
        self.planner = planner
        self.controller = controller
        self.target_speed = target_speed
        self.device = torch.device(device)

        self._rssm_state = None
        self._step = 0
        self._ego_history: list[dict] = []

    def setup(self, path_to_conf_file: Optional[str] = None):
        """Called once before the route starts."""
        self._rssm_state = None
        self._step = 0
        self._ego_history = []

    def sensors(self) -> list[dict]:
        return self.SENSORS

    def run_step(
        self,
        input_data: dict,          # CARLA sensor dict {"CAM_FRONT": (timestamp, array), ...}
        route_waypoints: np.ndarray,  # (N, 2) remaining route in ego frame
        ego_state: dict,           # {"x", "y", "yaw", "speed"}
    ) -> CARLAControlOutput:
        """
        One planning step.
        Called at 10 Hz in CARLA leaderboard.
        """
        self._ego_history.append(ego_state)
        if len(self._ego_history) > 5:
            self._ego_history.pop(0)

        images, intrinsics, extrinsics = self._extract_images(input_data)

        with torch.no_grad():
            bev = self.vision_enc(images, intrinsics, extrinsics)

        ego_t = torch.tensor([ego_state.get(k, 0.0) for k in ("x", "y", "yaw", "speed")],
                              dtype=torch.float32, device=self.device).unsqueeze(0)
        self._rssm_state = self.world_model.encode_current(bev, ego_t, self._rssm_state)

        from ..vla.base import VLAInput
        ego_hist = self._build_ego_history()
        goal_text = f"Navigate route of {len(route_waypoints)} remaining waypoints"
        vla_input = VLAInput(
            images=images.squeeze(0),
            ego_history=ego_hist,
            instruction=goal_text,
            world_latent=self._rssm_state.latent,
        )
        vla_output = self.vla.reason(vla_input)

        plan = self.planner.plan(self._rssm_state, vla_output)
        traj = plan["trajectory"].squeeze(0).cpu().numpy()  # (n_wp, 2)

        target_wp = traj[min(2, len(traj) - 1)]  # lookahead ~1s
        control = self._trajectory_to_control(target_wp, ego_state)

        self._step += 1
        return control

    def destroy(self):
        """Clean up (called after route ends)."""
        self._rssm_state = None

    def _extract_images(self, input_data: dict):
        cam_keys = ["CAM_FRONT", "CAM_LEFT", "CAM_RIGHT"]
        frames = []
        for k in cam_keys:
            if k in input_data:
                _, img = input_data[k]
                t = torch.from_numpy(img[:, :, :3].astype(np.float32) / 255.0).permute(2, 0, 1)
            else:
                t = torch.zeros(3, 600, 800)
            frames.append(t)
        images = torch.stack(frames, dim=0).unsqueeze(0).to(self.device)  # (1, 3, 3, H, W)
        N = images.shape[1]
        intrinsics = torch.eye(3).unsqueeze(0).unsqueeze(0).expand(1, N, -1, -1).to(self.device)
        extrinsics = torch.eye(4).unsqueeze(0).unsqueeze(0).expand(1, N, -1, -1).to(self.device)
        return images, intrinsics, extrinsics

    def _build_ego_history(self) -> torch.Tensor:
        hist = [[s.get(k, 0.0) for k in ("x", "y", "yaw", "speed")]
                for s in self._ego_history[-5:]]
        while len(hist) < 5:
            hist.insert(0, hist[0] if hist else [0, 0, 0, 0])
        return torch.tensor(hist, dtype=torch.float32, device=self.device)

    def _trajectory_to_control(self, target_wp: np.ndarray, ego: dict) -> CARLAControlOutput:
        """Pure Pursuit-like control from target waypoint."""
        dx, dy = target_wp[0], target_wp[1]
        angle = np.arctan2(dy, dx)
        steer = np.clip(angle / np.pi, -1.0, 1.0)

        speed = ego.get("speed", 0.0)
        speed_error = self.target_speed - speed
        throttle = np.clip(speed_error * 0.3, 0.0, 0.75)
        brake = np.clip(-speed_error * 0.3, 0.0, 1.0) if speed_error < -1.0 else 0.0

        return CARLAControlOutput(steer=float(steer), throttle=float(throttle), brake=float(brake))
