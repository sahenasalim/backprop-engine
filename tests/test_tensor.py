import numpy as np
import torch
from backprop_engine.tensor import Tensor
import pytest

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

@pytest.mark.parametrize("shape_a, shape_b", [
    ((3, 4), ()),
    ((3, 4), (4,)),
    ((3, 4), (1, 4)),
    ((3, 4), (3, 1)),
    ((2, 3, 4), (3, 1)),
])
def test_broadcast_add_mul(shape_a, shape_b):
    a_np = np.random.randn(*shape_a)
    b_np = np.random.randn(*shape_b)

    a, b = Tensor(a_np), Tensor(b_np)
    out = a * b + b
    out.backward()

    at = torch.tensor(a_np, requires_grad=True)
    bt = torch.tensor(b_np, requires_grad=True)
    outt = at * bt + bt
    outt.backward(torch.ones_like(outt))

    assert a.grad.shape == a.shape
    assert b.grad.shape == b.shape
    assert np.allclose(a.grad, at.grad.numpy())
    assert np.allclose(b.grad, bt.grad.numpy())

def test_matmul():
    a_np = np.random.randn(5, 3)
    b_np = np.random.randn(3, 4)

    a, b = Tensor(a_np), Tensor(b_np)
    out = a @ b
    out.backward()

    at = torch.tensor(a_np, requires_grad=True)
    bt = torch.tensor(b_np, requires_grad=True)
    outt = at @ bt
    outt.backward(torch.ones_like(outt))

    assert np.allclose(out.data, outt.detach().numpy())
    assert np.allclose(a.grad, at.grad.numpy())
    assert np.allclose(b.grad, bt.grad.numpy())

def test_relu():
    a_np = np.random.randn(4, 5)

    a = Tensor(a_np)
    out = a.relu()
    out.backward()

    at = torch.tensor(a_np, requires_grad=True)
    outt = at.relu()
    outt.backward(torch.ones_like(outt))

    assert np.allclose(out.data, outt.detach().numpy())
    assert np.allclose(a.grad, at.grad.numpy())