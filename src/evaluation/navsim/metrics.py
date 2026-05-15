"""
NAVSIM evaluation metrics.

PDMS = NC × DAC × EP × TTC × CF

Sub-metrics (all in [0, 1]):
  NC  – No at-fault Collision
  DAC – Drivable Area Compliance
  EP  – Ego Progress toward goal
  TTC – Time-To-Collision safety score
  CF  – Comfort (jerk, lateral accel)
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


def _iter_obstacle_polygons(obstacles_at_timestep: list) -> list:
    """Accept either one polygon or a list of polygons for a timestep."""
    if not obstacles_at_timestep:
        return []
    first = obstacles_at_timestep[0]
    if np.asarray(first).ndim == 1:
        return [obstacles_at_timestep]
    return obstacles_at_timestep


@dataclass
class NavsimMetrics:
    nc: float     # No at-fault Collision: 1 if no collision, 0 otherwise
    dac: float    # Drivable Area Compliance: fraction of time in drivable area
    ep: float     # Ego Progress: progress / planned_distance, capped at 1
    ttc: float    # TTC score: 1 - exp(-min_ttc / ttc_threshold)
    cf: float     # Comfort: 1 - normalized_jerk
    pdms: float   # Product of all above

    def __repr__(self) -> str:
        return (
            f"PDMS={self.pdms:.4f} | NC={self.nc:.2f} DAC={self.dac:.2f} "
            f"EP={self.ep:.2f} TTC={self.ttc:.2f} CF={self.cf:.2f}"
        )


def compute_nc(trajectory: np.ndarray, obstacle_polygons: list) -> float:
    """
    No at-fault Collision.
    trajectory: (T, 2) ego positions
    obstacle_polygons: list of (N, 2) obstacle footprints per timestep
    """
    if not obstacle_polygons:
        return 1.0
    try:
        from shapely.geometry import Point, Polygon
        ego_radius = 1.5  # meters, simplified circular footprint
        for t, (pos, obs_list) in enumerate(zip(trajectory, obstacle_polygons)):
            ego = Point(pos).buffer(ego_radius)
            for obs in _iter_obstacle_polygons(obs_list):
                if len(obs) >= 3 and ego.intersects(Polygon(obs)):
                    return 0.0
    except ImportError:
        # Without shapely: simple radius check
        for t, (pos, obs_list) in enumerate(zip(trajectory, obstacle_polygons)):
            for obs in _iter_obstacle_polygons(obs_list):
                center = np.mean(obs, axis=0) if len(obs) > 0 else pos
                if np.linalg.norm(pos - center) < 2.0:
                    return 0.0
    return 1.0


def compute_dac(trajectory: np.ndarray, drivable_mask: np.ndarray,
                origin: np.ndarray, resolution: float) -> float:
    """
    Drivable Area Compliance.
    trajectory: (T, 2) positions in world coords
    drivable_mask: (H, W) boolean BEV map, True = drivable
    origin: (2,) world position of mask [0, 0]
    resolution: meters per pixel
    """
    if drivable_mask is None:
        return 1.0  # assume compliant if no map
    H, W = drivable_mask.shape
    compliant = 0
    for pos in trajectory:
        px = int((pos[0] - origin[0]) / resolution)
        py = int((pos[1] - origin[1]) / resolution)
        if 0 <= px < W and 0 <= py < H and drivable_mask[py, px]:
            compliant += 1
    return compliant / max(len(trajectory), 1)


def compute_ep(
    trajectory: np.ndarray,
    goal_position: np.ndarray,
    planned_distance: float,
) -> float:
    """
    Ego Progress: how much of the planned distance ego covered toward goal.
    """
    if planned_distance < 1e-3:
        return 1.0
    progress = max(0.0, planned_distance - np.linalg.norm(trajectory[-1] - goal_position))
    return min(progress / planned_distance, 1.0)


def compute_ttc_score(
    ego_traj: np.ndarray,         # (T, 2)
    ego_velocities: np.ndarray,   # (T, 2)
    obstacle_trajs: list[np.ndarray],
    threshold_s: float = 1.5,
) -> float:
    """
    Time-to-collision score. min TTC → score via exponential mapping.
    """
    min_ttc = float("inf")
    for obs_traj in obstacle_trajs:
        T = min(len(ego_traj), len(obs_traj))
        for t in range(T):
            rel_pos = obs_traj[t] - ego_traj[t]
            rel_vel = ego_velocities[t]
            dist = np.linalg.norm(rel_pos)
            approach = np.dot(rel_vel, rel_pos / (dist + 1e-6))
            if approach > 0.1 and dist > 0:
                ttc = dist / approach
                min_ttc = min(min_ttc, ttc)

    if min_ttc == float("inf"):
        return 1.0
    return float(1.0 - np.exp(-min_ttc / threshold_s))


def compute_comfort(
    trajectory: np.ndarray,   # (T, 2)
    dt: float = 0.1,
    max_jerk: float = 0.5,    # m/s³ — NAVSIM threshold
) -> float:
    """Comfort score based on jerk magnitude."""
    if len(trajectory) < 3:
        return 1.0
    vel = np.diff(trajectory, axis=0) / dt
    accel = np.diff(vel, axis=0) / dt
    jerk = np.diff(accel, axis=0) / dt
    jerk_mag = np.linalg.norm(jerk, axis=-1)
    mean_jerk = jerk_mag.mean()
    return float(max(0.0, 1.0 - mean_jerk / max_jerk))


def compute_pdms(
    trajectory: np.ndarray,
    ego_velocities: np.ndarray,
    goal_position: np.ndarray,
    planned_distance: float,
    obstacle_polygons: list,
    obstacle_trajs: list,
    drivable_mask: np.ndarray | None = None,
    mask_origin: np.ndarray | None = None,
    mask_resolution: float = 0.5,
    dt: float = 0.1,
) -> NavsimMetrics:
    """Compute all NAVSIM metrics and PDMS."""
    nc  = compute_nc(trajectory, obstacle_polygons)
    dac = compute_dac(trajectory, drivable_mask,
                      mask_origin if mask_origin is not None else np.zeros(2),
                      mask_resolution)
    ep  = compute_ep(trajectory, goal_position, planned_distance)
    ttc = compute_ttc_score(trajectory, ego_velocities, obstacle_trajs)
    cf  = compute_comfort(trajectory, dt)

    pdms = nc * dac * ep * ttc * cf
    return NavsimMetrics(nc=nc, dac=dac, ep=ep, ttc=ttc, cf=cf, pdms=pdms)
