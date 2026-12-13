import numpy as np

def _unbroadcast(grad, shape):
    """Sum grad down to the given shape, undoing NumPy broadcasting."""
    # 1. sum away extra leading dimensions
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    # 2. sum over dimensions that were size 1 in the original
    for axis, size in enumerate(shape):
        if size == 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad

class Tensor:
    def __init__(self, data, _children=(), _op=""):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self._previous = set(_children)
        self._op = _op
        self._backward = lambda: None

    @property
    def shape(self):
        return self.data.shape

    def __repr__(self):
        return f"Tensor(shape={self.shape}, data={self.data})"

    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += _unbroadcast(1.0 * out.grad, self.shape)
            other.grad += _unbroadcast(1.0 * out.grad, other.shape)
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += _unbroadcast(other.data * out.grad, self.shape)
            other.grad += _unbroadcast(self.data * out.grad, other.shape)
        out._backward = _backward
        return out

    def backward(self):
        self.grad = np.ones_like(self.data)
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._previous:
                    build_topo(child)
                topo.append(v)

        build_topo(self)
        for v in reversed(topo):
            v._backward()

    def __matmul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data @ other.data, (self, other), "@")

        def _backward():
            self.grad += _unbroadcast(out.grad @ other.data.T, self.shape)
            other.grad += _unbroadcast(self.data.T @ out.grad, other.shape)
        out._backward = _backward
        return out
    
    def relu(self):
        out = Tensor(np.maximum(self.data, 0), (self,), "relu")

        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward
        return out

    def sum(self, axis=None, keepdims=False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")

        def _backward():
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)              
            self.grad += np.broadcast_to(g, self.shape)  
        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims=False):
        n = self.data.size if axis is None else self.shape[axis]
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / n)

    def __radd__(self, other):          
        return self + other

    def __rmul__(self, other):          
        return self * other

    def __neg__(self):                
        return self * -1

    def __sub__(self, other):           
        return self + (-other)

    def __rsub__(self, other):          
        return other + (-self)

    def __truediv__(self, other):       
        return self * other ** -1

    def __rtruediv__(self, other):      
        return other * self ** -1
    
    def __pow__(self, other):
        assert isinstance(other, (int, float)), "only int/float powers supported"
        out = Tensor(self.data ** other, (self,), f"**{other}")

        def _backward():
            self.grad += other * self.data ** (other - 1) * out.grad
        out._backward = _backward
        return out

    def exp(self):
        out = Tensor(np.exp(self.data), (self,), "exp")

        def _backward():
            self.grad += out.data * out.grad
        out._backward = _backward
        return out

    def log(self):
        out = Tensor(np.log(self.data), (self,), "log")

        def _backward():
            self.grad += out.grad / self.data
        out._backward = _backward
        return out
    
def cross_entropy(logits, targets):
    """Average softmax cross-entropy loss.

    logits:  Tensor of shape (N, C), raw scores for N examples and C classes
    targets: integer array of shape (N,), the correct class for each example
    """
    shifted = logits - logits.data.max(axis=1, keepdims=True)

    log_probs = shifted - shifted.exp().sum(axis=1, keepdims=True).log()

    one_hot = np.eye(logits.shape[1])[targets]
    return -(log_probs * one_hot).sum(axis=1).mean()