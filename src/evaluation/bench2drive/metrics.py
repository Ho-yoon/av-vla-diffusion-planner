"""
Bench2Drive evaluation metrics.

DS  = RC × IS   (Driving Score)
RC  = Route Completion [0, 1]
IS  = Infraction Score [0, 1] = product of per-infraction penalties

Infractions:
  - collision_vehicle:   penalty_factor 0.50
  - collision_walker:    penalty_factor 0.30
  - collision_other:     penalty_factor 0.65
  - red_light:           penalty_factor 0.70
  - stop_sign:           penalty_factor 0.80
  - speed_limit:         penalty_factor 0.80 (per > 20% violation)
  - agent_blocked:       penalty_factor 0.10 (being blocked > 90s)
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


INFRACTION_PENALTIES = {
    "collision_vehicle": 0.50,
    "collision_walker":  0.30,
    "collision_other":   0.65,
    "red_light":         0.70,
    "stop_sign":         0.80,
    "speed_limit":       0.80,
    "agent_blocked":     0.10,
}


@dataclass
class Bench2DriveMetrics:
    route_completion: float        # RC [0, 1]
    infraction_score: float        # IS [0, 1]
    driving_score: float           # DS = RC × IS
    infractions: dict[str, int] = field(default_factory=dict)
    route_length_m: float = 0.0
    completed_length_m: float = 0.0
    duration_s: float = 0.0

    def __repr__(self) -> str:
        inf_str = ", ".join(f"{k}={v}" for k, v in self.infractions.items() if v > 0)
        return (
            f"DS={self.driving_score:.3f} | RC={self.route_completion:.3f} "
            f"IS={self.infraction_score:.3f} | [{inf_str}]"
        )


def compute_infraction_score(infractions: dict[str, int]) -> float:
    """
    IS = product of (penalty_factor ^ count) for each infraction type.
    """
    score = 1.0
    for inf_type, count in infractions.items():
        if count > 0 and inf_type in INFRACTION_PENALTIES:
            score *= INFRACTION_PENALTIES[inf_type] ** count
    return score


def compute_route_completion(
    ego_trajectory: np.ndarray,   # (T, 2) ego positions
    route_waypoints: np.ndarray,  # (N, 2) planned route waypoints
    completion_radius: float = 2.0,
) -> tuple[float, float, float]:
    """
    RC = fraction of route waypoints reached within completion_radius.
    Returns: (rc, completed_length, total_length)
    """
    if len(route_waypoints) < 2:
        return 1.0, 0.0, 0.0

    total_len = np.sum(np.linalg.norm(np.diff(route_waypoints, axis=0), axis=-1))
    completed = 0
    completed_len = 0.0

    wp_idx = 0
    for pos in ego_trajectory:
        while wp_idx < len(route_waypoints) - 1:
            dist = np.linalg.norm(pos - route_waypoints[wp_idx])
            if dist < completion_radius:
                if wp_idx > 0:
                    completed_len += np.linalg.norm(
                        route_waypoints[wp_idx] - route_waypoints[wp_idx - 1]
                    )
                wp_idx += 1
                completed += 1
            else:
                break

    rc = min(completed_len / (total_len + 1e-6), 1.0)
    return rc, completed_len, total_len


def compute_driving_score(
    ego_trajectory: np.ndarray,
    route_waypoints: np.ndarray,
    infractions: dict[str, int],
    duration_s: float = 0.0,
    completion_radius: float = 2.0,
) -> Bench2DriveMetrics:
    rc, comp_len, total_len = compute_route_completion(ego_trajectory, route_waypoints,
                                                        completion_radius)
    is_score = compute_infraction_score(infractions)
    ds = rc * is_score

    return Bench2DriveMetrics(
        route_completion=rc,
        infraction_score=is_score,
        driving_score=ds,
        infractions=infractions,
        route_length_m=total_len,
        completed_length_m=comp_len,
        duration_s=duration_s,
    )
