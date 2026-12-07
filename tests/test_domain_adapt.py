import pytest
import torch
import torch.nn as nn

from ekgclf.models.domain_adapt import DomainAdaptationModel, DomainAdversarialNN


@pytest.mark.parametrize("lam", [0.0, 0.5, 1.0])
def test_grl_reverses_once(lam):
    torch.manual_seed(0)
    dom_head = DomainAdversarialNN(in_features=8, hidden=16)
    model = DomainAdaptationModel(nn.Identity(), nn.Linear(8, 3), dom_head)

    x = torch.randn(4, 8, requires_grad=True)
    _, logits_d = model(x, lambda_grl=lam)
    (g,) = torch.autograd.grad(logits_d.sum(), x)

    x2 = x.detach().clone().requires_grad_(True)
    (g_plain,) = torch.autograd.grad(dom_head.net(x2).sum(), x2)

    assert torch.allclose(g, -lam * g_plain, atol=1e-6)
