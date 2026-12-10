class Value:

    def __init__(self, data, _children=(), _op=""):
        self.data = data
        self._previous = set(_children)
        self._op = _op

    def __repr__(self):
        return f"Value(data:{self.data})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")
        return out

