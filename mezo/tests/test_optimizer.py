import pytest
import torch
from mezo.optimizer import MeZO


def test_seed_replay_matches_explicit_spsa():
    parameter = torch.nn.Parameter(torch.tensor([1., -2.]))
    original = parameter.detach().clone()
    seed, lr, epsilon = 7, 0.01, 0.001
    z = torch.randn(2, generator=torch.Generator().manual_seed(seed))
    derivative = (((original + epsilon*z)**2).sum() - ((original - epsilon*z)**2).sum()) / (2*epsilon)
    MeZO([parameter], lr, epsilon).step(lambda: (parameter**2).sum(), seed)
    torch.testing.assert_close(parameter, original-lr*derivative*z, atol=1e-5, rtol=1e-5)
    assert parameter.grad is None


def test_failed_closure_restores_parameters():
    p = torch.nn.Parameter(torch.tensor([1., 2.]))
    original = p.detach().clone()
    calls = 0
    def closure():
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError('failure')
        return p.square().sum()
    with pytest.raises(RuntimeError):
        MeZO([p], .01, .001).step(closure, 3)
    torch.testing.assert_close(p, original)


def test_nonfinite_loss_does_not_update():
    p = torch.nn.Parameter(torch.ones(2))
    with pytest.raises(FloatingPointError):
        MeZO([p], .01, .001).step(lambda: float('nan'), 3)
    torch.testing.assert_close(p, torch.ones(2))
