# tests/test_tensor_nn.py
import numpy as np
import torch
import torch.nn.functional as F
from backprop_engine.tensor import cross_entropy
from backprop_engine.tensor_nn import Linear, ReLU, Sequential


def test_mlp_against_pytorch():
    model = Sequential(Linear(4, 8), ReLU(), Linear(8, 3))
    x = np.random.randn(5, 4)                 # 5 examples, 4 features
    y = np.random.randint(0, 3, size=5)       # 3 classes

    loss = cross_entropy(model(x), y)
    model.zero_grad()
    loss.backward()

    # same network in PyTorch, with copies of our weights
    W1, b1, W2, b2 = [torch.tensor(p.data, requires_grad=True) for p in model.parameters()]
    xt = torch.tensor(x)
    logits = (xt @ W1 + b1).relu() @ W2 + b2
    losst = F.cross_entropy(logits, torch.tensor(y, dtype=torch.long))
    losst.backward()

    assert np.allclose(loss.data, losst.item())
    for p, pt in zip(model.parameters(), [W1, b1, W2, b2]):
        assert p.grad.shape == p.data.shape
        assert np.allclose(p.grad, pt.grad.numpy())