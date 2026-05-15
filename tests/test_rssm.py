"""Unit tests for RSSM world model."""
import pytest
import torch
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models.world_model.rssm import RSSM, RSSMState


@pytest.fixture
def rssm():
    return RSSM(embed_dim=32, action_dim=3, h_dim=64, z_dim=8, min_std=0.1)


class TestRSSMState:
    def test_latent_dim(self, rssm):
        state = rssm.initial_state(2, torch.device("cpu"))
        assert state.latent.shape == (2, 64 + 8)

    def test_initial_state_zeros(self, rssm):
        state = rssm.initial_state(4, torch.device("cpu"))
        assert torch.allclose(state.h, torch.zeros(4, 64))
        assert torch.allclose(state.z, torch.zeros(4, 8))


class TestRSSMForward:
    def test_imagine_step_output_shape(self, rssm):
        B = 3
        state = rssm.initial_state(B, torch.device("cpu"))
        action = torch.randn(B, 3)
        next_state = rssm.imagine_step(state, action)
        assert next_state.h.shape == (B, 64)
        assert next_state.z.shape == (B, 8)

    def test_observe_step_returns_prior_and_posterior(self, rssm):
        B = 2
        state = rssm.initial_state(B, torch.device("cpu"))
        action = torch.randn(B, 3)
        embed = torch.randn(B, 32)
        prior, post = rssm.observe_step(state, action, embed)
        assert prior.h.shape == (B, 64)
        assert post.h.shape == (B, 64)
        assert prior.h is not post.h or not torch.allclose(prior.z, post.z)

    def test_prior_and_posterior_share_h(self, rssm):
        """Prior and posterior must have the same deterministic h (same GRU output)."""
        B = 2
        state = rssm.initial_state(B, torch.device("cpu"))
        action = torch.randn(B, 3)
        embed = torch.randn(B, 32)
        prior, post = rssm.observe_step(state, action, embed)
        assert torch.allclose(prior.h, post.h)

    def test_observe_sequence(self, rssm):
        B, T = 2, 5
        embeds = torch.randn(B, T, 32)
        actions = torch.randn(B, T, 3)
        priors, posts = rssm.observe_sequence(embeds, actions)
        assert len(priors) == T
        assert len(posts) == T

    def test_imagine_sequence(self, rssm):
        B, T = 3, 8
        state = rssm.initial_state(B, torch.device("cpu"))
        actions = torch.randn(B, T, 3)
        states = rssm.imagine_sequence(state, actions)
        assert len(states) == T
        assert states[-1].h.shape == (B, 64)


class TestRSSMKL:
    def test_kl_nonnegative(self, rssm):
        B = 4
        state = rssm.initial_state(B, torch.device("cpu"))
        action = torch.randn(B, 3)
        embed = torch.randn(B, 32)
        prior, post = rssm.observe_step(state, action, embed)
        kl = RSSM.kl_loss(prior, post, free_bits=0.0)
        assert kl.item() >= 0.0

    def test_kl_zero_for_same_distribution(self, rssm):
        """KL(q||p) = 0 when q == p (same mean and std)."""
        B = 2
        mean = torch.zeros(B, 8)
        log_std = torch.zeros(B, 8)
        state_a = RSSMState(h=torch.zeros(B, 64), z=mean, mean=mean, log_std=log_std)
        state_b = RSSMState(h=torch.zeros(B, 64), z=mean, mean=mean, log_std=log_std)
        kl = RSSM.kl_loss(state_a, state_b, free_bits=0.0)
        assert abs(kl.item()) < 1e-5

    def test_kl_sequence(self, rssm):
        B, T = 2, 6
        embeds = torch.randn(B, T, 32)
        actions = torch.randn(B, T, 3)
        priors, posts = rssm.observe_sequence(embeds, actions)
        kl = RSSM.kl_loss_sequence(priors, posts, free_bits=1.0)
        assert kl.item() >= 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
