import numpy as np
import torch
import pytest
import torch.nn.functional as F
from backprop_engine.tensor import Tensor, cross_entropy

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

@pytest.mark.parametrize("axis, keepdims", [
    (None, False),   # everything → one number
    (0, False),      # down the columns
    (1, False),      # across the rows
    (1, True),       # across the rows, keep shape (3, 1)
])
def test_sum_mean(axis, keepdims):
    a_np = np.random.randn(3, 4)

    a = Tensor(a_np)
    out = (a.sum(axis=axis, keepdims=keepdims) * 2 + a.mean(axis=axis, keepdims=keepdims)).sum()
    out.backward()

    at = torch.tensor(a_np, requires_grad=True)
    dim = axis if axis is not None else (0, 1)
    outt = (at.sum(dim=dim, keepdim=keepdims) * 2 + at.mean(dim=dim, keepdim=keepdims)).sum()
    outt.backward()

    assert np.allclose(out.data, outt.item())
    assert np.allclose(a.grad, at.grad.numpy())

def test_tensor_ops_against_pytorch():
    a_np = np.random.rand(3, 4) + 0.5     # positive, so ** -1 is safe
    b_np = np.random.rand(4) + 0.5        # broadcast like a bias

    def build(a, b):
        c = (2 - a) * b / 3 + 1 / a
        d = (-c + a ** 2 - b).relu()
        return (d * 3 + c).mean()

    a, b = Tensor(a_np), Tensor(b_np)
    out = build(a, b)
    out.backward()

    at = torch.tensor(a_np, requires_grad=True)
    bt = torch.tensor(b_np, requires_grad=True)
    outt = build(at, bt)
    outt.backward()

    assert np.allclose(out.data, outt.item())
    assert np.allclose(a.grad, at.grad.numpy())
    assert np.allclose(b.grad, bt.grad.numpy())

def test_exp_log():
    a_np = np.random.rand(3, 4) + 0.5      # positive, so log is safe

    a = Tensor(a_np)
    out = (a.exp() * 0.1 + a.log()).sum()
    out.backward()

    at = torch.tensor(a_np, requires_grad=True)
    outt = (at.exp() * 0.1 + at.log()).sum()
    outt.backward()

    assert np.allclose(out.data, outt.item())
    assert np.allclose(a.grad, at.grad.numpy())

def test_cross_entropy():
    logits_np = np.random.randn(8, 10) * 3      # 8 examples, 10 classes
    targets = np.random.randint(0, 10, size=8)

    logits = Tensor(logits_np)
    loss = cross_entropy(logits, targets)
    loss.backward()

    lt = torch.tensor(logits_np, requires_grad=True)
    losst = F.cross_entropy(lt, torch.tensor(targets, dtype=torch.long))
    losst.backward()

    assert np.allclose(loss.data, losst.item())
    assert np.allclose(logits.grad, lt.grad.numpy())


def test_cross_entropy_large_logits():
    logits = Tensor(np.array([[1000.0, 0.0, 0.0]]))
    loss = cross_entropy(logits, np.array([0]))
    loss.backward()
    assert np.isfinite(loss.data)               # no overflow
    assert np.all(np.isfinite(logits.grad))