# Architecture

## Data Flow

```
t=0: cameras (N, 3, H, W) + ego [x,y,yaw,speed]
           │
           ▼
   VisionEncoder (DINOv2 + IPM)
           │ BEV (256, 200, 200)
           ▼
   ObservationEncoder
           │ embed (256,)
           ▼
   RSSM.observe_step(prev_state, action, embed)
     ├── h_t = GRU(cat(z_{t-1}, a_{t-1}), h_{t-1})    [deterministic]
     ├── prior:     z_t ~ N(μ_p(h_t), σ_p(h_t))
     └── posterior: z_t ~ N(μ_q(h_t, embed), σ_q(h_t, embed))
           │ RSSMState(h, z)  latent = cat(h, z) → (544,)
           │
           ├──► ObservationDecoder → predicted BEV + reward + terminal
           │    [training only]
           │
           ▼
   VLABase.reason(images, ego_history, instruction)
     ├── ClaudeVLA:  Anthropic API vision → JSON → text embed
     └── LocalVLA:   Phi-3/LLaMA → JSON → LLM hidden state
           │ VLAOutput.guidance_embedding (512,)
           │
           ▼
   ContextFusion([RSSM latent 544, VLA embed 512] → context 256)
           │
           ▼
   FlowMatching.sample(context, n_samples=16, n_steps=10)
     for t in [0, 1) step 0.1:
       x_{t+dt} = x_t + dt * v_θ(x_t, t, context)
           │ trajectory samples (16, 12, 2)
           │
           ▼
   KinematicScorer → best trajectory (12, 2)  [x,y in ego BEV, 0.5s steps]
           │
           ▼
   NavsimAdapter  → 8-waypoint submission (PDMS eval)
   Bench2DriveAdapter → VehicleControl (CARLA eval)
```

## Training Schedule

```
Phase 1: World Model (offline, ~24h on 1xA100)
  - Dataset: nuPlan sensor sequences (or CARLA recordings)
  - Loss: L_recon + L_ego + β * KL(posterior || prior)
  - Batch size: 8, seq_len: 8, lr: 3e-4

Phase 2: VLA (frozen world model, ~2h)
  - ClaudeVLA: zero-shot (no training needed)
  - LocalVLA: LoRA fine-tune on driving QA dataset, 2-4 epochs

Phase 3: Flow Planner (frozen encoder + world model, ~8h)
  - Dataset: expert demonstrations as (context → trajectory) pairs
  - Loss: rectified flow MSE
  - Batch: 64, n_waypoints: 12, lr: 1e-3

Phase 4: Joint fine-tune (optional, ~4h)
  - Unfreeze planner + VLA head
  - RL reward: PDMScorerDiff on CARLA closed-loop
```

## Dimensions Reference

| Tensor | Shape | Notes |
|--------|-------|-------|
| BEV feature | (B, 256, 200, 200) | 0.5m/px, 100×100m area |
| RSSM embed | (B, 256) | from ObservationEncoder |
| RSSM h | (B, 512) | GRU deterministic state |
| RSSM z | (B, 32) | stochastic latent |
| RSSM latent | (B, 544) | cat(h, z) |
| VLA embed | (B, 512) | guidance embedding |
| Context | (B, 256) | after ContextFusion |
| Trajectory | (B, 12, 2) | x,y at 0.5s intervals |
