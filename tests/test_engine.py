import pytest
import math
import torch
from backprop_engine.engine import Value
from backprop_engine.nn import Neuron, Layer, MLP

def test_add_values():
    assert (Value(2.0) + Value(5.0)).data == pytest.approx(7.0)

def test_add_value_and_number():
    assert (Value(4) + 6).data == 10

def test_add_tracks_graph():
    a = Value(2.0)
    b = Value(3.0)
    c = a + b
    assert c._previous == {a, b}
    assert c._op == "+"

def test_mul_values():
    assert (Value(0.2) * Value(0.5)).data == pytest.approx(0.1)

def test_mul_value_and_number():
    assert (Value(4) * 6).data == 24

def test_mul_tracks_graph():
    a = Value(2.0)
    b = Value(3.0)
    c = a * b
    assert c._previous == {a, b}
    assert c._op == "*"

def test_manual_backward():
    a = Value(2.0); b = Value(-3.0); c = Value(10.0)
    e = a * b
    L = e + c

    L.grad = 1.0
    L._backward()
    e._backward()

    assert e.grad == 1.0
    assert c.grad == 1.0
    assert a.grad == -3.0
    assert b.grad == 2.0

def test_backward_auto():
    a = Value(2.0); b = Value(-3.0); c = Value(10.0)
    L = a * b + c
    L.backward()
    assert L.grad == 1.0
    assert a.grad == -3.0
    assert b.grad == 2.0
    assert c.grad == 1.0

def test_backward_reused_node():
    a = Value(3.0)
    b = a * a + a        # b = a² + a, so db/da = 2a + 1 = 7
    b.grad               # (just to show it starts at 0.0)
    b.backward()
    assert a.grad == 7.0

def test_radd():
    a = Value(2.0)
    b = 3 + a
    assert b.data == 5.0
    b.backward()
    assert a.grad == 1.0

def test_rmul():
    a = Value(2.0)
    b = 3 * a
    assert b.data == 6.0
    b.backward()
    assert a.grad == 3.0

def test_rsub():
    a = Value(2.0)
    b = 3 - a
    assert b.data == 1.0
    b.backward()
    assert a.grad == -1.0

def test_sub_values():
    assert (Value(2.0) - Value(5.0)).data == pytest.approx(-3.0)

def test_sub_value_and_number():
    assert (Value(6) - 2).data == 4

def test_sub_backward():
    a = Value(5.0); b = Value(3.0)
    c = a - b
    assert c.data == 2.0
    c.backward()
    assert a.grad == 1.0
    assert b.grad == -1.0

def test_pow():
    a = Value(3.0)
    b = a ** 2
    assert b.data == 9.0
    b.backward()
    assert a.grad == 6.0          # 2 · 3¹

def test_pow_negative():
    a = Value(2.0)
    b = a ** -1                   # 1/a
    assert b.data == 0.5
    b.backward()
    assert a.grad == pytest.approx(-0.25)   # -1 · 2⁻² = -1/4

def test_div():
    a = Value(6.0); b = Value(2.0)
    c = a / b
    assert c.data == 3.0
    c.backward()
    assert a.grad == pytest.approx(0.5)     # 1/b
    assert b.grad == pytest.approx(-1.5)    # -a/b²

def test_rtruediv():
    a = Value(4.0)
    b = 2 / a
    assert b.data == 0.5
    b.backward()
    assert a.grad == pytest.approx(-0.125)  # -2/a²

def test_tanh():
    a = Value(0.5)
    b = a.tanh()
    assert b.data == pytest.approx(math.tanh(0.5))
    b.backward()
    assert a.grad == pytest.approx(1 - math.tanh(0.5) ** 2)

def test_exp():
    a = Value(2.0)
    b = a.exp()
    assert b.data == pytest.approx(math.exp(2.0))
    b.backward()
    assert a.grad == pytest.approx(math.exp(2.0))

def test_tanh_large_input():
    a = Value(400.0)
    b = a.tanh()                 
    assert b.data == pytest.approx(1.0)
    b.backward()
    assert a.grad == pytest.approx(0.0)   

def test_relu_positive():
    a = Value(3.0)
    b = a.relu()
    assert b.data == 3.0
    b.backward()
    assert a.grad == 1.0

def test_relu_negative():
    a = Value(-2.0)
    b = a.relu()
    assert b.data == 0.0
    b.backward()
    assert a.grad == 0.0

def build(a, b):
    """Same expression for both."""
    c = a * b + b ** 3
    d = (c - a / b).tanh() + 2 - 1 / a
    e = (a * 0.5).exp() * d + (b - 3).relu() + (-a).relu()
    return e ** 2 / 4 + 3 * e


def test_against_pytorch():
    # engine
    a = Value(-1.0)
    b = Value(0.5)
    out = build(a, b)
    out.backward()

    # PyTorch
    at = torch.tensor(-1.0, dtype=torch.double, requires_grad=True)
    bt = torch.tensor(0.5, dtype=torch.double, requires_grad=True)
    outt = build(at, bt)
    outt.backward()

    assert out.data == pytest.approx(outt.item())
    assert a.grad == pytest.approx(at.grad.item())
    assert b.grad == pytest.approx(bt.grad.item())

def test_neuron():
    n = Neuron(3, nonlin=False)          
    out = n([1.0, 2.0, -1.0])
    assert len(n.parameters()) == 4
    out.backward()
    assert all(p.grad != 0 for p in n.parameters())

def test_neuron_relu():
    n = Neuron(3)                        # relu by default
    out = n([1.0, 2.0, -1.0])
    assert out.data >= 0                 

def test_layer():
    layer = Layer(3, 4)
    outs = layer([1.0, 2.0, -1.0])
    assert len(outs) == 4                           # one output per neuron
    assert all(o.data >= 0 for o in outs)           # relu outputs
    assert len(layer.parameters()) == 4 * (3 + 1)   # 16 parameters

def test_mlp():
    model = MLP(3, [4, 4, 1])
    out = model([2.0, 3.0, -1.0])
    assert isinstance(out, Value)                   
    assert len(model.parameters()) == 41
    out.backward()
    assert any(p.grad != 0 for p in model.parameters())

def test_zero_grad():
    model = MLP(3, [4, 1])
    model([1.0, 2.0, 3.0]).backward()
    model.zero_grad()
    assert all(p.grad == 0.0 for p in model.parameters())