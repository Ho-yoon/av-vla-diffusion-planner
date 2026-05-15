# Bench2Drive Setup Guide

## Prerequisites

1. **CARLA 0.9.15**: https://github.com/carla-simulator/carla/releases/tag/0.9.15
2. **Bench2Drive repo**: `git clone https://github.com/Thinklab-SJTU/Bench2Drive`
3. CARLA Python egg: `easy_install carla-0.9.15-py3.x-linux-x86_64.egg`

## Quick Start

```bash
# 1. Start CARLA server
./CarlaUE4.sh -prefernvidia -RenderOffScreen -carla-world-port=2000 &
sleep 10

# 2. Run evaluation
python scripts/eval_bench2drive.py \
  --config configs/eval/bench2drive.yaml \
  --checkpoint outputs/planner_best.pt

# 3. Or with Docker (CARLA as service)
docker compose --profile bench2drive up -d carla
docker compose run av-vla \
  python scripts/eval_bench2drive.py --config configs/eval/bench2drive.yaml
```

## Integrating with CARLA Leaderboard Format

Our `Bench2DriveAdapter` implements the required interface:

```python
from src.evaluation.bench2drive.adapter import Bench2DriveAdapter

# In your leaderboard submission script:
class MyAgent(Bench2DriveAdapter):
    def setup(self, path_to_conf):
        super().setup(path_to_conf)
        # Load checkpoints here

    def sensors(self):
        return self.SENSORS  # or customize

    def run_step(self, input_data, timestamp):
        ego_state = self._get_ego_from_hero()
        route_wps = self._get_remaining_route()
        control = super().run_step(input_data, route_wps, ego_state)
        return carla.VehicleControl(
            steer=control.steer,
            throttle=control.throttle,
            brake=control.brake,
        )
```

## Metrics

| Metric | Formula | Best |
|--------|---------|------|
| DS | RC × IS | 1.0 |
| RC | completed_len / total_len | 1.0 |
| IS | ∏ penalty^count | 1.0 |

## 220 Official Routes

Routes span 10 towns with varying:
- Weather: noon, sunset, rain, fog, night
- Density: empty, normal, dense traffic
- Scenarios: turns, junctions, roundabouts, parking
