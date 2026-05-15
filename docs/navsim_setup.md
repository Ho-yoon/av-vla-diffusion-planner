# NAVSIM Setup Guide

## Prerequisites

1. **nuPlan dataset** license (free for research): https://www.nuscenes.org/nuplan
2. **nuplan-devkit**: `pip install git+https://github.com/motional/nuplan-devkit`
3. NAVSIM framework: `pip install git+https://github.com/autonomousvision/navsim`

## Data Layout

```
/data/nuplan/
  dataset/
    nuplan-v1.1/
      splits/
        mini/               # 64 logs, ~2GB
        trainval/           # full set, ~1TB
          sensor_blobs/     # camera images
          nuplan_meta/      # metadata JSON
```

## Running Evaluation

```bash
python scripts/eval_navsim.py \
  --config configs/eval/navsim.yaml \
  --checkpoint outputs/planner_best.pt

# Results saved to:
# outputs/navsim_submission/   — trajectory JSON files
# outputs/navsim_metrics.json  — PDMS breakdown
```

## PDMS Thresholds (from NAVSIM paper)

| Sub-metric | Threshold |
|------------|-----------|
| TTC (time-to-collision) | 1.5 s |
| Comfort jerk | 0.5 m/s³ |
| DAC radius | 0.5 m from drivable area boundary |

## Submitting to NAVSIM Leaderboard

```bash
# Zip the submission folder
zip -r navsim_submission.zip outputs/navsim_submission/

# Upload at: https://huggingface.co/spaces/OpenDriveLab/NAVSIM
```
