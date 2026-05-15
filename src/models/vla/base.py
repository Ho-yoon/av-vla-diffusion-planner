"""Abstract VLA base — swap Claude / LLaMA / Mistral without touching the planner."""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import torch


@dataclass
class VLAInput:
    """Everything the VLA sees at one timestep."""
    # (N_cams, 3, H, W) — raw camera images
    images: torch.Tensor
    # (T_history, state_dim) — ego kinematics history [x, y, yaw, speed]
    ego_history: torch.Tensor
    # (T_history, action_dim) — past actions
    action_history: Optional[torch.Tensor] = None
    # natural language goal / route instruction
    instruction: str = "Follow the road and reach the destination safely."
    # optional map elements as text
    map_context: Optional[str] = None
    # RSSM latent (h, z) from world model — can be None before world model trained
    world_latent: Optional[torch.Tensor] = None


@dataclass
class VLAOutput:
    """Structured output from the VLA reasoner."""
    # Chain-of-thought reasoning trace (text)
    reasoning: str
    # Soft goal embedding fed into the flow planner as conditioning
    # shape: (reasoning_dim,)
    guidance_embedding: torch.Tensor
    # Optional: predicted high-level command
    command: str = "follow_lane"  # follow_lane | turn_left | turn_right | stop
    # Confidence in this reasoning (0-1)
    confidence: float = 1.0
    # Predicted risk level (0=none, 1=low, 2=medium, 3=high)
    risk_level: int = 0


class VLABase(ABC):
    """
    Abstract VLA interface.

    Concrete implementations:
      - ClaudeVLA   : uses Anthropic API (vision + text)
      - LocalVLA    : uses local transformer (LLaMA / Mistral / Phi-3)

    The planner only depends on VLAOutput.guidance_embedding,
    so any implementation that fills that field is plug-in compatible.
    """

    def __init__(self, reasoning_dim: int = 512, device: str = "cpu"):
        self.reasoning_dim = reasoning_dim
        self.device = torch.device(device)

    @abstractmethod
    def reason(self, vla_input: VLAInput) -> VLAOutput:
        """
        Run VLA reasoning for one scene.
        Must fill VLAOutput.guidance_embedding with shape (reasoning_dim,).
        """
        ...

    @abstractmethod
    def encode_reasoning_to_embedding(self, reasoning: str) -> torch.Tensor:
        """Convert reasoning text → fixed-size embedding for the planner."""
        ...

    def batch_reason(self, inputs: list[VLAInput]) -> list[VLAOutput]:
        """Default: sequential reasoning. Override for batched inference."""
        return [self.reason(inp) for inp in inputs]

    @staticmethod
    def command_to_index(command: str) -> int:
        mapping = {"follow_lane": 0, "turn_left": 1, "turn_right": 2, "stop": 3}
        return mapping.get(command, 0)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(reasoning_dim={self.reasoning_dim})"
