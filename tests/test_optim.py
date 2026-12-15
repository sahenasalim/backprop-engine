# tests/test_optim.py
import numpy as np
import pytest
import torch
from backprop_engine.tensor import Tensor
from backprop_engine.optim import SGD, Adam


@pytest.mark.parametrize("make_ours, make_torch", [
    (lambda p: SGD(p, lr=0.1),                lambda p: torch.optim.SGD(p, lr=0.1)),
    (lambda p: SGD(p, lr=0.1, momentum=0.9),  lambda p: torch.optim.SGD(p, lr=0.1, momentum=0.9)),
    (lambda p: Adam(p, lr=0.01),              lambda p: torch.optim.Adam(p, lr=0.01)),
])
def test_optimizer_matches_pytorch(make_ours, make_torch):
    w_np = np.random.randn(4, 3)
    grads = [np.random.randn(4, 3) for _ in range(5)]   # 5 steps of fake gradients

    w = Tensor(w_np.copy())
    opt = make_ours([w])

    wt = torch.tensor(w_np.copy(), requires_grad=True)
    optt = make_torch([wt])

    for g in grads:
        w.grad = g.copy()
        opt.step()

        wt.grad = torch.tensor(g)
        optt.step()

    assert np.allclose(w.data, wt.detach().numpy())