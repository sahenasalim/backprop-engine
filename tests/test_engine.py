import pytest
from backprop_engine.engine import Value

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