# backprop-engine

![tests](https://github.com/sahenasalim/backprop-engine/actions/workflows/tests.yml/badge.svg)

A from-scratch automatic differentiation engine in Python, built in two stages: a **scalar engine** for understanding backpropagation one number at a time, and a **vectorized Tensor engine** on NumPy that trains a neural network on MNIST to **97.8% test accuracy**. Every gradient is checked against PyTorch.

<p align="center">
  <img src="examples/moons_training.gif" width="480" alt="An MLP learning to separate two moons, trained with the scalar engine">
</p>

## Highlights

- **Scalar autograd (`Value`):** reverse-mode backpropagation over a dynamically built graph, with `+ - * / **`, `tanh`, `exp` and `relu`
- **Vectorized autograd (`Tensor`):** the same design on NumPy arrays, with matrix multiply, full broadcasting support in the backward pass, `sum`/`mean` reductions and numerically stable softmax cross-entropy
- **Neural network modules:** `Neuron`, `Layer` and `MLP` for the scalar engine, and `Linear`, `ReLU` and `Sequential` for tensors
- **Optimizers:** SGD with momentum and Adam, matching `torch.optim` exactly
- **Tested:** every operation, layer and optimizer is compared against PyTorch, and the tests run on every push with GitHub Actions

## Results

### MNIST: comparing optimizers

The same network (784 → 128 → 10, ReLU), the same starting weights and the same data order. Only the optimizer changes.

<p align="center">
  <img src="examples/optimizer_comparison.png" width="480" alt="Test accuracy per epoch for SGD, SGD with momentum and Adam">
</p>

| Optimizer | Epoch 1 | Best (10 epochs) |
|---|---|---|
| SGD, lr 0.1 | 92.39% | 96.85% |
| SGD + momentum 0.9, lr 0.01 | 92.07% | 96.91% |
| Adam, lr 0.001 | **94.58%** | **97.78%** |

Adam beat plain SGD's 15-epoch result (97.31%) within 4 epochs. With momentum set to the same effective step size as plain SGD, it made little difference on this fairly easy problem.

### Speed: scalar vs. Tensor vs. PyTorch

Time per image for one training step (forward and backward), same network, float64, on a laptop CPU:

<p align="center">
  <img src="examples/benchmark.png" width="480" alt="Bar chart of time per image for the three engines">
</p>

| Engine | ms per image | |
|---|---|---|
| scalar `Value` | 2,463 | baseline |
| `Tensor` (NumPy) | 0.079 | **about 31,000× faster** |
| PyTorch | 0.011 | about 7× faster than `Tensor` |

At the scalar engine's speed, one pass over MNIST would take around 41 hours. The Tensor engine does it in seconds. Most of the remaining gap to PyTorch is Python overhead per operation and memory allocation, since the matrix multiplications themselves run in similar optimized libraries.

### Two moons

The scalar engine trains an MLP (2 → 16 → 16 → 1) to 100% accuracy on a non-linearly separable dataset.

<p align="center">
  <img src="examples/moons_boundary.png" width="480" alt="Learned decision boundary on the two moons dataset">
</p>

## Quick start

```bash
git clone https://github.com/sahenasalim/backprop-engine.git
cd backprop-engine
pip install -e ".[dev,examples]"

python -m pytest                       # run all tests
python -m examples.moons               # scalar engine on two moons
python -m examples.mnist               # Tensor engine on MNIST
python -m examples.compare_optimizers  # SGD vs. momentum vs. Adam
python -m examples.benchmark           # speed comparison
```

The core library depends only on NumPy. PyTorch is used in the tests, as a reference.

## Usage

### Scalar engine

```python
from backprop_engine.engine import Value

a = Value(2.0)
b = Value(-3.0)
c = (a * b + b ** 2).tanh()
c.backward()

print(a.grad, b.grad)   # dc/da and dc/db
```

### Tensor engine

```python
import numpy as np
from backprop_engine.tensor import cross_entropy
from backprop_engine.tensor_nn import Linear, ReLU, Sequential
from backprop_engine.optim import Adam

model = Sequential(Linear(784, 128), ReLU(), Linear(128, 10))
opt = Adam(model.parameters(), lr=0.001)

x = np.random.randn(64, 784)             # a batch of 64 inputs
y = np.random.randint(0, 10, size=64)    # their labels

loss = cross_entropy(model(x), y)
opt.zero_grad()
loss.backward()
opt.step()
```

## Project structure

```
backprop_engine/
├── engine.py      scalar Value with autograd
├── nn.py          Neuron, Layer, MLP for the scalar engine
├── tensor.py      vectorized Tensor with autograd, cross_entropy
├── tensor_nn.py   Linear, ReLU, Sequential
└── optim.py       SGD (with momentum), Adam
tests/             each operation, layer and optimizer checked against PyTorch
examples/          two moons, MNIST, optimizer comparison, benchmark
NOTES.md           design notes: what I learned building this
```

## Design notes

[NOTES.md](NOTES.md) explains the reasoning behind the engine: how the chain rule becomes code, why gradients have to accumulate, how backpropagation is ordered, how gradients flow back through broadcasting, and the numerical-stability issues found along the way.

## Acknowledgements

The scalar engine was built while studying [micrograd](https://github.com/karpathy/micrograd) by [Andrej Karpathy](https://github.com/karpathy) and his lecture [The spelled-out intro to neural networks and backpropagation](https://www.youtube.com/watch?v=VMj-3S1tku0). The Tensor engine, optimizers, MNIST experiments and benchmarks extend that work.

## License

MIT
