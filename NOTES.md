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

## 9. Making it fast: from single numbers to arrays

The scalar engine tracks every single number as its own object. That's great for
understanding backprop, but far too slow for real data. One layer on MNIST would
create millions of these objects.

So I built a second engine, `Tensor`. It uses the same ideas (a graph of operations,
a small backward function for each one, and the same backward ordering), but each
node holds a whole NumPy array instead of one number. Now `x @ W` is one step in the
graph, and NumPy does the heavy arithmetic in fast C code.

One rule holds everything together: **a tensor's gradient always has the same shape
as the tensor itself.** Most of the tricky work in this engine is about keeping that
rule true when shapes change.

## 10. Broadcasting: where the shapes stop matching

NumPy lets you add a small array to a bigger one by quietly reusing it. For example,
adding one bias row to every row of a batch:

```
X           + b (reused in each row)   = out
[[1, 2, 3],   [[10, 20, 30],             [[11, 22, 33],
 [4, 5, 6]]    [10, 20, 30]]              [14, 25, 36]]
```

The forward pass just works. The backward pass doesn't: the gradient coming back has
the shape of `out` (2 rows), but `b` is only 1 row.

The fix comes from asking a simple question: if I nudge `b[0]`, what changes? Both
rows of the output change, because `b[0]` was used in both. So its gradient is the
**sum** of the gradients from every place it was used. It's the same reason a value
used twice in the scalar engine adds up its gradients with `+=`.

In code, a small helper sums the gradient back down to the original shape:

```python
def _unbroadcast(grad, shape):
    while grad.ndim > len(shape):          # extra dimensions added in front
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):    # dimensions of size 1 that were stretched
        if size == 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad
```

| Original shape | Used as | Sum over | Gradient shape |
|---|---|---|---|
| `()` (one number) | `(N, 3)` | everything | `()` |
| `(3,)` (a row) | `(N, 3)` | the rows | `(3,)` |
| `(N, 1)` (a column) | `(N, 3)` | the columns | `(N, 1)` |

A nice symmetry fell out of this: **broadcasting and summing are opposites.**
Broadcasting copies forward and sums backward. `sum` adds forward and copies backward.

I test every one of these shape cases against PyTorch.

## 11. Matrix multiply: let the shapes tell you the answer

For `out = A @ B`, I didn't need to memorize the gradient formulas. The shapes leave
only one option:

- `A` is `(N, k)`, so its gradient must be `(N, k)`. The only way to get that from the
  pieces available is `out.grad @ B.T`.
- `B` is `(k, m)`, so its gradient must be `(k, m)`. The only way is `A.T @ out.grad`.

It's really the same rule as multiplying two numbers (each side's gradient is "the
other side times the gradient from above"), with transposes to make the shapes fit.
Checking shapes like this has become my go-to way of working out or double-checking
any backward pass.
