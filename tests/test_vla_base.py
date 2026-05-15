"""Unit tests for VLA abstract base and modular structure."""
import pytest
import torch
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models.vla.base import VLABase, VLAInput, VLAOutput


class MockVLA(VLABase):
    """Minimal concrete VLA for testing the base interface."""

    def reason(self, vla_input: VLAInput) -> VLAOutput:
        embedding = torch.zeros(self.reasoning_dim)
        return VLAOutput(
            reasoning="Test reasoning: scene is clear.",
            guidance_embedding=embedding,
            command="follow_lane",
            confidence=0.9,
            risk_level=0,
        )

    def encode_reasoning_to_embedding(self, reasoning: str) -> torch.Tensor:
        return torch.zeros(self.reasoning_dim)


class TestVLABase:
    @pytest.fixture
    def vla(self):
        return MockVLA(reasoning_dim=128, device="cpu")

    def test_reason_returns_vlao_output(self, vla):
        images = torch.randn(2, 3, 224, 400)
        ego = torch.randn(5, 4)
        inp = VLAInput(images=images, ego_history=ego)
        out = vla.reason(inp)
        assert isinstance(out, VLAOutput)

    def test_guidance_embedding_shape(self, vla):
        images = torch.randn(1, 3, 224, 400)
        ego = torch.randn(5, 4)
        inp = VLAInput(images=images, ego_history=ego)
        out = vla.reason(inp)
        assert out.guidance_embedding.shape == (128,)

    def test_command_to_index_mapping(self):
        assert VLABase.command_to_index("follow_lane") == 0
        assert VLABase.command_to_index("turn_left") == 1
        assert VLABase.command_to_index("turn_right") == 2
        assert VLABase.command_to_index("stop") == 3
        assert VLABase.command_to_index("unknown") == 0

    def test_batch_reason(self, vla):
        inputs = [
            VLAInput(images=torch.randn(1, 3, 64, 64), ego_history=torch.randn(5, 4))
            for _ in range(3)
        ]
        outputs = vla.batch_reason(inputs)
        assert len(outputs) == 3
        assert all(isinstance(o, VLAOutput) for o in outputs)

    def test_encode_reasoning(self, vla):
        emb = vla.encode_reasoning_to_embedding("pedestrian crossing ahead, slow down")
        assert emb.shape == (128,)

    def test_vla_input_default_instruction(self):
        inp = VLAInput(images=torch.zeros(1, 3, 64, 64), ego_history=torch.zeros(5, 4))
        assert "safely" in inp.instruction.lower() or len(inp.instruction) > 0


class TestVLAOutput:
    def test_risk_levels(self):
        emb = torch.zeros(64)
        for risk in range(4):
            out = VLAOutput(reasoning="", guidance_embedding=emb, risk_level=risk)
            assert 0 <= out.risk_level <= 3

    def test_confidence_range(self):
        emb = torch.zeros(64)
        out = VLAOutput(reasoning="", guidance_embedding=emb, confidence=0.75)
        assert 0.0 <= out.confidence <= 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
