"""Local LLM VLA adapter — works with LLaMA-3, Mistral, Phi-3, etc."""
from __future__ import annotations
import json
from typing import Optional
import torch
import torch.nn as nn

from .base import VLABase, VLAInput, VLAOutput

_INSTRUCTION_TEMPLATE = """\
<|system|>
You are an autonomous driving assistant. Analyze the scene and return JSON with keys:
reasoning, command (follow_lane|turn_left|turn_right|stop), risk_level (0-3), confidence (0-1).
<|end|>
<|user|>
Navigation: {instruction}
Ego state: speed={speed:.1f}m/s, yaw={yaw:.0f}deg
{map_ctx}
Respond with JSON only.
<|end|>
<|assistant|>"""


class LocalVLA(VLABase):
    """
    VLA using a local HuggingFace transformer.
    Default: Phi-3-mini-4k-instruct (4B, fits in 8GB VRAM).
    Override model_id for LLaMA-3-8B, Mistral-7B, etc.

    Note: vision is handled separately via a vision encoder;
    this adapter uses text-only input for simplicity.
    For multimodal (LLaVA-style), subclass and override _build_prompt.
    """

    def __init__(
        self,
        model_id: str = "microsoft/Phi-3-mini-4k-instruct",
        reasoning_dim: int = 512,
        device: str = "auto",
        load_in_4bit: bool = True,
        max_new_tokens: int = 256,
    ):
        device_str = "cpu" if device == "auto" else device
        super().__init__(reasoning_dim=reasoning_dim, device=device_str)

        self.max_new_tokens = max_new_tokens

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        except ImportError:
            raise ImportError("pip install transformers accelerate bitsandbytes")

        quant_config = None
        if load_in_4bit:
            quant_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)

        self._tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        self._model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=quant_config,
            device_map=device,
            trust_remote_code=True,
            torch_dtype=torch.float16,
        )
        self._model.eval()

        # Projection from LLM hidden states → planner conditioning dim
        hidden = self._model.config.hidden_size
        self._proj = nn.Linear(hidden, reasoning_dim)
        self._proj.to(self.device)

    def reason(self, vla_input: VLAInput) -> VLAOutput:
        prompt = self._build_prompt(vla_input)
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                output_hidden_states=True,
                return_dict_in_generate=True,
            )

        gen_ids = outputs.sequences[0][inputs.input_ids.shape[1]:]
        raw = self._tokenizer.decode(gen_ids, skip_special_tokens=True)

        # Use last hidden state of first generated token for embedding
        embedding = self._extract_embedding(outputs)

        parsed = self._parse_response(raw)
        return VLAOutput(
            reasoning=parsed.get("reasoning", raw),
            guidance_embedding=embedding,
            command=parsed.get("command", "follow_lane"),
            confidence=float(parsed.get("confidence", 1.0)),
            risk_level=int(parsed.get("risk_level", 0)),
        )

    def encode_reasoning_to_embedding(self, reasoning: str) -> torch.Tensor:
        """Encode text reasoning to planner embedding via mean-pool + projection."""
        inputs = self._tokenizer(reasoning, return_tensors="pt", max_length=128, truncation=True)
        inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = self._model(**inputs, output_hidden_states=True)
            last_h = out.hidden_states[-1]          # (1, T, H)
            pooled = last_h.mean(dim=1).squeeze(0)  # (H,)
            return self._proj(pooled).to(self.device)

    def _build_prompt(self, vla_input: VLAInput) -> str:
        ego = vla_input.ego_history[-1]  # most recent step
        speed = ego[3].item() if len(ego) > 3 else 0.0
        yaw = float(ego[2].item()) * 57.3  # rad → deg
        map_ctx = f"Map: {vla_input.map_context}" if vla_input.map_context else ""
        return _INSTRUCTION_TEMPLATE.format(
            instruction=vla_input.instruction,
            speed=speed, yaw=yaw, map_ctx=map_ctx,
        )

    def _extract_embedding(self, outputs) -> torch.Tensor:
        try:
            first_gen_hs = outputs.hidden_states[0]  # tuple of layers
            last_layer = first_gen_hs[-1]             # (1, 1, H)
            pooled = last_layer.squeeze(0).squeeze(0) # (H,)
            return self._proj(pooled.to(self.device))
        except (AttributeError, IndexError):
            return torch.zeros(self.reasoning_dim, device=self.device)

    @staticmethod
    def _parse_response(raw: str) -> dict:
        try:
            s = raw.find("{")
            e = raw.rfind("}") + 1
            if s >= 0 and e > s:
                return json.loads(raw[s:e])
        except json.JSONDecodeError:
            pass
        return {"reasoning": raw, "command": "follow_lane", "risk_level": 0, "confidence": 0.5}
