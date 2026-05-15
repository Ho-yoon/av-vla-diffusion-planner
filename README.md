# AV VLA + Diffusion Planner

**VLA reasoning → latent world model → flow-matching trajectory planner**, evaluated on NAVSIM and Bench2Drive.

## Architecture

```
Camera images (multi-view)
        │
        ▼
┌──────────────────────┐
│   Vision Encoder     │  DINOv2 / EVA-CLIP (frozen or fine-tuned)
│   (BEV projection)   │
└──────────┬───────────┘
           │ BEV features
     ┌─────▼──────────────────────────────────────┐
     │          RSSM World Model                  │
     │  h_t = GRU(h_{t-1}, z_{t-1}, a_{t-1})     │
     │  z_t ~ q(z|h_t, o_t)  [posterior]          │
     │  z_t ~ p(z|h_t)       [prior]              │
     │  Decoder: z_t → ô_t (future BEV)           │
     └─────┬──────────────┬────────────────────────┘
           │ latent (h,z)  │ scene context
           │               ▼
           │     ┌─────────────────┐
           │     │   VLA Reasoner  │  Modular: Claude / LLaMA / Mistral
           │     │  (chain-of-     │  Input: BEV + ego state + instruction
           │     │   thought)      │  Output: reasoning trace + soft guidance
           │     └────────┬────────┘
           │              │ reasoning embedding
           ▼              ▼
     ┌──────────────────────────────────────────┐
     │     Flow Matching Trajectory Planner     │
     │   v_θ(x_t, t, ctx) = (x_1 - x_0)        │
     │   ODE: dx/dt = v_θ(x, t)                │
     │   Output: P(trajectory | scene, VLA)     │
     └────────────────────────────────────────── ┘
           │
           ▼
  ┌────────────────────────────────────┐
  │  Evaluation                        │
  │  NAVSIM → PDMS (NC/DAC/EP/TTC/CF) │
  │  Bench2Drive → DS / RC / IS        │
  └────────────────────────────────────┘
```

## Components

| Module | Location | Description |
|--------|----------|-------------|
| VLA base | `src/models/vla/` | Abstract base + Claude/Local adapters |
| RSSM | `src/models/world_model/rssm.py` | DreamerV3-style recurrent world model |
| Flow planner | `src/models/planner/flow_matching.py` | Rectified flow trajectory sampler |
| NAVSIM adapter | `src/evaluation/navsim/` | PDMS scorer + submission interface |
| Bench2Drive | `src/evaluation/bench2drive/` | DS/RC/IS metrics + CARLA adapter |

## Quick Start

```bash
# Offline smoke run; no dataset, API key, or GPU required.
python3 examples/quick_start.py

# Optional: install for development and run tests.
python3 -m pip install -e ".[dev]"
python3 -m pytest

# Train synthetic world-model and planner baselines.
python3 scripts/train_world_model.py --config configs/train/world_model.yaml
python3 scripts/train_planner.py --config configs/train/planner.yaml
```

The quick-start example wires together a deterministic local VLA stub, one
RSSM observation step, flow-matching trajectory sampling, and NAVSIM-style
PDMS metric computation. Full NAVSIM / Bench2Drive adapters are present under
`src/evaluation/`, but dataset-specific evaluation entrypoints are intentionally
left to the benchmark integration layer.

## Training Pipeline

```
1. Pre-train RSSM world model on sensor sequences
   → learns compressed scene representation

2. Train VLA reasoner (or use Claude API, zero-shot)
   → learns to interpret scene + output guidance

3. Train flow planner conditioned on (RSSM latent + VLA reasoning)
   → learns trajectory distribution given world state + intent

4. Fine-tune end-to-end with RL on simulator signal (optional)
```

## Key Design Decisions

| Decision | Choice | Reason |
|----------|--------|--------|
| World model | RSSM (GRU-based) | Stable training, single GPU |
| Planner | Rectified Flow (not DDPM) | 10x faster sampling, better for RT |
| VLA | Modular base class | Swap Claude ↔ LLaMA without retraining planner |
| Evaluation | Adapter layer | Decoupled from NAVSIM/B2D internal APIs |

## Failure Cases & Limitations

- RSSM struggles with long-horizon prediction (> 4s) in dense traffic
- Flow planner can produce physically infeasible trajectories without hard constraints
- VLA reasoning latency (Claude API) is ~500ms — not real-time; use cached or local model for RT
- NAVSIM adapter requires nuPlan dataset license
- Bench2Drive adapter requires CARLA 0.9.15
