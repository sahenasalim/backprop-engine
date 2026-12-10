import pytest
from backprop_engine.engine import Value

def test_add_values():
    assert (Value(2.0) + Value(5.0)).data == pytest.approx(7.0)

def test_add_value_and_number():
    assert (Value(4) + 6).data == 10
