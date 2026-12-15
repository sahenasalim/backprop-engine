# Design Notes

How the engine works, the decisions behind it, and the problems I ran into while building it.

The scalar engine follows Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd). The Tensor engine, optimizers and experiments extend it.

**Scalar engine**
1. [Gradients as sensitivity](#1-gradients-as-sensitivity)
2. [Building the graph](#2-building-the-graph)
3. [The chain rule](#3-the-chain-rule)
4. [Backward functions](#4-backward-functions)
5. [Accumulating gradients](#5-accumulating-gradients)
6. [Ordering the backward pass](#6-ordering-the-backward-pass)

**Tensor engine**

7. [From numbers to arrays](#7-from-numbers-to-arrays)
8. [Broadcasting](#8-broadcasting)
9. [Matrix multiply](#9-matrix-multiply)
10. [Numerical stability](#10-numerical-stability)

**Training**

11. [Resetting gradients](#11-resetting-gradients)
12. [Comparing optimizers](#12-comparing-optimizers)
13. [Performance](#13-performance)

---

## 1. Gradients as sensitivity

A gradient tells you how much the output moves when you nudge an input, and in which direction.

For `c = a * b` with `a = 2` and `b = -3`, nudging `a` up by 0.001 moves `c` down by 0.003. So `dc/da = -3`, which is exactly `b`.

Any gradient can be estimated this way:

```python
(f(x + h) - f(x)) / h
```

Too large an `h` picks up the curvature of the function, and too small (around 1e-12) is dominated by rounding error. Values around 1e-4 work well. Backprop computes gradients exactly, so this estimate is only used to check it.

## 2. Building the graph

Python turns operators into method calls: `a + b` runs `a.__add__(b)`. Because `Value` defines these methods, ordinary expressions like `a * b + c` build a computation graph as they're evaluated.

Each result stores its inputs and the operation that produced it. Plain numbers are wrapped as `Value`s first, so every input has somewhere to store a gradient.

## 3. The chain rule

Working backward through `L = a * b + c`, with `e = a * b`:

| Node | Gradient | Reason |
|---|---|---|
| `L` | 1 | the output with respect to itself |
| `e`, `c` | 1 | addition passes the gradient through |
| `a` | -3 | `b × e.grad` |
| `b` | 2 | `a × e.grad` |

`a` reaches `L` only through `e`, so the rates multiply: `dL/da = (de/da) × (dL/de)`.

Every node follows the same rule: local derivative times the gradient arriving from above. No node needs to see the rest of the graph, so the same logic works for five nodes or five million.

## 4. Backward functions

Each operation creates a small function that knows how to send gradients back to its own inputs, and attaches it to its result:

```python
def _backward():
    self.grad += other.data * out.grad
    other.grad += self.data * out.grad
out._backward = _backward
```

Because each operation brings its own rule, the engine never needs a central table of derivatives. Adding a new operation means writing its forward and backward together in one place.

My first version of this used `other.grad` instead of `other.data`. Nothing crashed. Every gradient was just silently 0. Autograd bugs are usually like that, which is why every operation is tested against PyTorch.

## 5. Accumulating gradients

In `b = a + a`, both inputs are the same object. With `=` instead of `+=`, the second update overwrites the first, and `a.grad` comes out as 1 instead of 2.

A value used in several places receives a gradient from each of them, and those have to be added together. Tests on `a + a`, `a * a` and `a * a + a` fail if `+=` is replaced with `=`.

## 6. Ordering the backward pass

A node can only pass its gradient on after it has received everything from the nodes above it. A depth-first topological sort gives that order:

```python
def build_topo(v):
    if v not in visited:
        visited.add(v)
        for child in v._previous:
            build_topo(child)
        topo.append(v)          # added after all of its inputs
```

Reversing the list goes from the output back to the inputs. The output's gradient is set to 1 before the pass starts. Each step multiplies by the gradient from above, so without that starting value every gradient would be 0.

---

## 7. From numbers to arrays

The scalar engine creates one Python object per number. One MNIST layer would need millions of them per image, which is far too slow.

The `Tensor` engine keeps the same design (a graph, a backward function per operation, the same ordering), but each node holds a NumPy array. `x @ W` becomes a single node, and NumPy does the arithmetic in compiled code.

One rule holds the engine together: a tensor's gradient always has the same shape as the tensor. Most of the difficult work is keeping that true when shapes change.

## 8. Broadcasting

NumPy lets a smaller array combine with a larger one by reusing it. Adding a bias row to every row of a batch:

```
X           + b (reused in each row)   = out
[[1, 2, 3],   [[10, 20, 30],             [[11, 22, 33],
 [4, 5, 6]]    [10, 20, 30]]              [14, 25, 36]]
```

The forward pass works on its own. The backward pass doesn't: the incoming gradient has the shape of `out` (two rows), while `b` is a single row.

Since `b[0]` was used in both rows, nudging it changes both outputs. Its gradient is the sum of the gradients from every position it was used in, the same accumulation idea as section 5. A helper sums the gradient back to the original shape:

```python
def _unbroadcast(grad, shape):
    while grad.ndim > len(shape):          # dimensions added in front
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):    # size-1 dimensions that were stretched
        if size == 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad
```

| Original shape | Used as | Summed over | Gradient shape |
|---|---|---|---|
| `()` | `(N, 3)` | everything | `()` |
| `(3,)` | `(N, 3)` | rows | `(3,)` |
| `(N, 1)` | `(N, 3)` | columns | `(N, 1)` |

Broadcasting and `sum` turn out to be opposites. Broadcasting copies forward and sums backward, while `sum` adds forward and copies backward. Every shape case is tested against PyTorch.

## 9. Matrix multiply

For `out = A @ B`, the gradient formulas follow from the shapes:

- `A` is `(N, k)`, so its gradient must be `(N, k)`. The only product that gives that shape is `out.grad @ B.T`.
- `B` is `(k, m)`, so its gradient must be `(k, m)`. The only product that gives that is `A.T @ out.grad`.

This is the same rule as multiplying two numbers (each side's gradient is the other side times the gradient from above), with transposes to line up the shapes. Checking shapes like this is a reliable way to derive or verify any backward pass.

## 10. Numerical stability

Two formulas that are mathematically correct still failed in practice.

**tanh.** The textbook version uses `exp(2x)`, which overflows for large inputs, so `tanh(400)` crashed even though the answer is 1. `math.tanh` handles large inputs safely.

**Softmax cross-entropy.** Softmax takes `exp` of every score, so one large score produces infinity and the loss becomes `nan`. The stable version:

```python
shifted = logits - logits.data.max(axis=1, keepdims=True)
log_probs = shifted - shifted.exp().sum(axis=1, keepdims=True).log()
```

Subtracting each row's maximum leaves the probabilities unchanged but keeps every `exp` input at or below 0. Computing log-probabilities directly avoids taking the log of a very small number. The maximum is treated as a constant, since the shift doesn't affect the result.

The loss is built from existing operations, so it needs no hand-written backward function. A test with a score of 1000 checks that the loss and gradients stay finite.

---

## 11. Resetting gradients

Gradients add up within a backward pass (section 5), and they keep adding up across training steps unless cleared. Without a reset, each step's gradients pile onto the last ones and the updates drift. Every training step calls `zero_grad()` before `backward()`, as in PyTorch.

## 12. Comparing optimizers

Plain SGD steps directly against the gradient. On noisy mini-batches it zigzags, and every weight uses the same step size.

- **Momentum** keeps a running average of recent gradients, so consistent directions build up and noise cancels out.
- **Adam** also tracks each weight's average squared gradient and scales its step by it, which gives each weight its own effective learning rate. Its averages start at zero, so early steps are bias-corrected.

All three were trained on MNIST with the same network, starting weights and data order:

| Optimizer | Epoch 1 | Best in 10 epochs |
|---|---|---|
| SGD, lr 0.1 | 92.39% | 96.85% |
| SGD + momentum 0.9, lr 0.01 | 92.07% | 96.91% |
| Adam, lr 0.001 | 94.58% | 97.78% |

Adam passed SGD's 15-epoch result (97.31%) within 4 epochs. Momentum made little difference because its learning rate was set to match plain SGD's effective step size, which leaves only the smoothing effect, and MNIST is easy enough that smoothing doesn't matter much.

Both optimizers are tested against `torch.optim` using identical weights and gradients over several steps.

## 13. Performance

Time per image for one training step (784 → 128 → 10, float64, laptop CPU):

| Engine | ms per image |
|---|---|
| Scalar `Value` | 2,463 |
| `Tensor` | 0.079 (~31,000× faster) |
| PyTorch | 0.011 (~7× faster than `Tensor`) |

The jump from scalar to Tensor comes from working on whole arrays: the maths is the same, with far fewer Python objects. At scalar speed, one pass over MNIST would take about 41 hours.

The remaining gap to PyTorch isn't the matrix maths, since both use optimized libraries for that. It's the overhead around each operation: my engine runs Python code to create each result, its backward function and its graph links, and allocates new arrays for every intermediate value. PyTorch does this bookkeeping in C++ and reuses memory.