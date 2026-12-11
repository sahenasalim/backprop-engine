import numpy as np
import torch
from backprop_engine.tensor import Tensor

def test_add_mul_same_shape():
    a_np = np.random.randn(3, 4)
    b_np = np.random.randn(3, 4)

    a, b = Tensor(a_np), Tensor(b_np)
    out = a * b + a
    out.backward()

    at = torch.tensor(a_np, requires_grad=True)
    bt = torch.tensor(b_np, requires_grad=True)
    outt = at * bt + at
    outt.backward(torch.ones_like(outt))

    assert np.allclose(out.data, outt.detach().numpy())
    assert np.allclose(a.grad, at.grad.numpy())
    assert np.allclose(b.grad, bt.grad.numpy())