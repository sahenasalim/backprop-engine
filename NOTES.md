# Notes on Building an Autograd Engine

What I learned while building `backprop-engine`: the design choices, the bugs I hit, and why each piece of the engine exists.
Built while studying [micrograd](https://github.com/karpathy/micrograd) by Andrej Karpathy.

---

## 1. Derivatives as sensitivity

A derivative answers one question: *if I nudge this input, how much does the output move, and in which direction?*

For `c = a * b` with `a = 2`, `b = -3`, nudging `a` up by 0.001 moves `c` down by 0.003, so `dc/da = -3`. The sign gives the direction and the size gives the strength. In general, `dc/da = b`: each extra unit of `a` adds one more copy of `b` to `c`.

This can be estimated numerically with a small step `h`:

```python
(f(x + h) - f(x)) / h
```

`h` is a measurement tool, not a learning rate. If it's too large, the estimate picks up the curvature of the function. If it's too small (around 1e-12), floating-point rounding dominates. Values around 1e-3 to 1e-4 work well. Backprop computes derivatives exactly, so this numerical estimate is only used to check it.

## 2. Building the graph with operator overloading

Python calls dunder methods for operator syntax: `a + b` calls `a.__add__(b)`. By defining `__add__` and `__mul__` on `Value`, ordinary math expressions build a computation graph as they're evaluated. Each result records:

- `_previous`: the input nodes. It's a **set**, so a reused input like the one in `a + a` is stored only once.
- `_op`: the operation that produced it.

Leaf nodes such as `Value(2.0)` have no inputs, which is why `_children=()` and `_op=""` are defaults. The leading underscores mark them as internal: users only need `.data` and `.grad`.

Plain numbers are converted to `Value` before any computation (`Value(2.0) + 3`), because every input has to be a graph node with somewhere to store a gradient.

## 3. Backprop by hand: local rules and the chain rule

For `L = a * b + c`, working backward from the output:

| Node | Gradient | Reason |
|---|---|---|
| `L` | 1 | `dL/dL = 1` |
| `e = a*b`, `c` | 1 | `+` passes the gradient through unchanged |
| `a` | -3 | `b × e.grad` |
| `b` | 2 | `a × e.grad` |

**The chain rule:** `a` affects `L` only through `e`, so the rates multiply:

```
dL/da = (de/da) × (dL/de)
```

A nudge to `a` changes `e` by `de/da`, and that change in `e` moves `L` by `dL/de`. The general pattern for every node is **local derivative × gradient arriving from above**. Each node needs only local information, and that's why backprop scales to millions of nodes.

## 4. Implementing `_backward` with closures

Every operation creates its own `_backward` function and attaches it to the output node:

```python
def _backward():
    self.grad += other.data * out.grad
    other.grad += self.data * out.grad
out._backward = _backward
```

Points I had to work through:

- **It's a closure.** A new `_backward` is created per operation, and each one remembers its own `self`, `other` and `out`. A method defined in the class body wouldn't know which nodes to update.
- **Attaching is required.** A function defined inside a method is a local variable. Without `out._backward = _backward`, it's discarded when the method returns and every gradient stays 0. I confirmed this by removing the line.
- **It returns nothing.** It writes gradients onto the input nodes in place, so the next node in the backward pass can read them.
- **Leaves get `lambda: None`, not `None`.** Backprop calls `_backward()` on every node, so leaves need a callable that does nothing.

## 5. Bugs that taught me something

**Why `+=` and not `=`.** In `b = a + a`, `self` and `other` are the same object. With `=`, the second line overwrites the first contribution, giving `a.grad = 1` instead of 2. A node used in several places has to accumulate gradient from each of them. I wrote reused-node tests (`a + a`, `a * a`, `a * a + a`) that fail if `+=` is changed to `=`.

## 6. Ordering the backward pass with topological sort

A node's `_backward` can only run after every node above it has pushed its gradient down. Otherwise it passes along an incomplete gradient.

```python
def build_topo(v):
    if v not in visited:
        visited.add(v)
        for child in v._previous:
            build_topo(child)
        topo.append(v)          # appended only after all its inputs
```

This depth-first traversal lists inputs before outputs. Reversing the list gives the order backprop needs. `visited` makes sure a shared node is processed once.

The pass starts with `self.grad = 1.0`, because every `_backward` multiplies by `out.grad`. Without that seed, every gradient would be 0.

## 7. Testing

Autograd bugs are usually silent: the code runs and the numbers are wrong. So each piece has a test:

- each operation's local backward rule on its own
- chains of operations
- reused nodes (to catch `=` vs `+=`)
- Values mixed with plain numbers
- decimal results compared with `pytest.approx`, since `0.1 + 0.2 != 0.3` in floating point

## 8. Correct formula, unsafe numbers

My first `tanh` used the textbook formula:

    t = (math.exp(2 * x) - 1) / (math.exp(2 * x) + 1)

It's mathematically correct, but `math.exp(800)` overflows, so `Value(400).tanh()`
crashed with `OverflowError`, even though tanh(400) is simply 1.0. `math.tanh`
handles large inputs safely. Large pre-activations do happen during training, so
this would have crashed real runs, not just edge cases.

Lesson: a formula can be mathematically correct and still be numerically unsafe.
Prefer library functions built for numerical stability, and test extreme inputs.
