"""Claude API VLA adapter — no local GPU required for reasoning."""
from __future__ import annotations
import base64
import json
import os
from typing import Optional
import numpy as np
import torch
import torch.nn as nn

from .base import VLABase, VLAInput, VLAOutput

_SYSTEM_PROMPT = """\
You are an autonomous driving assistant. You receive:
- Front-view camera image(s)
- Ego vehicle kinematic history
- A navigation instruction

Respond ONLY with valid JSON matching this schema:
{
  "reasoning": "<step-by-step analysis of the scene>",
  "command": "<follow_lane|turn_left|turn_right|stop>",
  "risk_level": <0|1|2|3>,
  "key_objects": ["<object1>", "<object2>"],
  "confidence": <0.0-1.0>
}

Be concise. Prioritize safety. Risk 3 = immediate danger."""

_USER_TEMPLATE = """\
Navigation instruction: {instruction}

Ego history (last {n_steps} steps, format [x, y, yaw_deg, speed_mps]):
{ego_history}

Analyze the scene and respond with JSON."""


class _TextEmbedder(nn.Module):
    """Lightweight text → fixed-dim embedding using a small learned projection."""

    def __init__(self, vocab_size: int = 50000, embed_dim: int = 256, out_dim: int = 512):
        super().__init__()
        # Character n-gram hashing trick for fast, dependency-free embedding
        self.out_dim = out_dim
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, 512),
            nn.GELU(),
            nn.Linear(512, out_dim),
        )
        self._embed_dim = embed_dim

    def _hash_embed(self, text: str) -> torch.Tensor:
        """Deterministic bag-of-ngrams hashing to embed_dim."""
        vec = torch.zeros(self._embed_dim)
        for n in (1, 2, 3):
            for i in range(len(text) - n + 1):
                h = hash(text[i:i+n]) % self._embed_dim
                vec[abs(h)] += 1.0
        norm = vec.norm()
        return vec / (norm + 1e-8)

    def forward(self, text: str) -> torch.Tensor:
        base = self._hash_embed(text)
        return self.proj(base.unsqueeze(0)).squeeze(0)


class ClaudeVLA(VLABase):
    """
    VLA reasoner backed by Claude claude-sonnet-4-6 vision.

    Usage:
        vla = ClaudeVLA(api_key=os.environ["ANTHROPIC_API_KEY"])
        output = vla.reason(vla_input)
        # output.guidance_embedding → (512,) tensor for the flow planner
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-sonnet-4-6",
        reasoning_dim: int = 512,
        max_tokens: int = 512,
        device: str = "cpu",
        use_prompt_cache: bool = True,
    ):
        super().__init__(reasoning_dim=reasoning_dim, device=device)
        self.model = model
        self.max_tokens = max_tokens
        self.use_prompt_cache = use_prompt_cache

        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise ValueError("ANTHROPIC_API_KEY not set")

        try:
            import anthropic
            self._client = anthropic.Anthropic(api_key=key)
        except ImportError:
            raise ImportError("pip install anthropic")

        self._embedder = _TextEmbedder(out_dim=reasoning_dim).to(self.device)
        self._embedder.eval()

    def reason(self, vla_input: VLAInput) -> VLAOutput:
        content = self._build_content(vla_input)

        # System prompt with cache_control for prompt caching (reduces cost ~90%)
        system = [{"type": "text", "text": _SYSTEM_PROMPT}]
        if self.use_prompt_cache:
            system[0]["cache_control"] = {"type": "ephemeral"}

        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": content}],
        )

        raw = response.content[0].text.strip()
        parsed = self._parse_response(raw)

        reasoning_text = parsed.get("reasoning", raw)
        embedding = self.encode_reasoning_to_embedding(reasoning_text)

        return VLAOutput(
            reasoning=reasoning_text,
            guidance_embedding=embedding,
            command=parsed.get("command", "follow_lane"),
            confidence=float(parsed.get("confidence", 1.0)),
            risk_level=int(parsed.get("risk_level", 0)),
        )

    def encode_reasoning_to_embedding(self, reasoning: str) -> torch.Tensor:
        with torch.no_grad():
            return self._embedder(reasoning).to(self.device)

    def _build_content(self, vla_input: VLAInput) -> list[dict]:
        content = []

        # Add camera images
        images_np = vla_input.images.cpu().numpy()
        for i, img in enumerate(images_np[:4]):  # max 4 cameras
            img_uint8 = (img.transpose(1, 2, 0) * 255).clip(0, 255).astype("uint8")
            png_bytes = self._numpy_to_png_bytes(img_uint8)
            b64 = base64.standard_b64encode(png_bytes).decode()
            content.append({
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": b64},
            })

        # Ego history text
        ego = vla_input.ego_history.cpu().numpy()
        ego_text = "\n".join(
            f"  t-{len(ego)-i}: x={row[0]:.1f}, y={row[1]:.1f}, "
            f"yaw={np.degrees(row[2]):.0f}°, speed={row[3]:.1f}m/s"
            for i, row in enumerate(ego)
        )

        text = _USER_TEMPLATE.format(
            instruction=vla_input.instruction,
            n_steps=len(ego),
            ego_history=ego_text,
        )
        if vla_input.map_context:
            text += f"\n\nMap context: {vla_input.map_context}"

        content.append({"type": "text", "text": text})
        return content

    @staticmethod
    def _numpy_to_png_bytes(img: "np.ndarray") -> bytes:
        """Convert HxWx3 uint8 array to PNG bytes without PIL dependency."""
        try:
            import io
            from PIL import Image
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, format="PNG")
            return buf.getvalue()
        except ImportError:
            # Fallback: minimal PNG (just works for non-zero images)
            import struct, zlib
            def write_chunk(chunk_type, data):
                c = chunk_type + data
                return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)
            h, w = img.shape[:2]
            raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))
            return (
                b"\x89PNG\r\n\x1a\n"
                + write_chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                + write_chunk(b"IDAT", zlib.compress(raw))
                + write_chunk(b"IEND", b"")
            )

    @staticmethod
    def _parse_response(raw: str) -> dict:
        try:
            start = raw.find("{")
            end = raw.rfind("}") + 1
            if start >= 0 and end > start:
                return json.loads(raw[start:end])
        except json.JSONDecodeError:
            pass
        return {"reasoning": raw, "command": "follow_lane", "risk_level": 0, "confidence": 0.5}
