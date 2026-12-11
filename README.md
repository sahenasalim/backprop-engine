# backprop-engine

A from-scratch automatic differentiation engine and neural network library in pure Python.

![Training on two moons](examples/moons_training.gif)

## Features
- Scalar autograd engine: +, *, -, /, **, tanh, exp, relu
- Reverse-mode backpropagation with topological sort
- Neural network library: Neuron, Layer, MLP
- Every gradient verified against PyTorch (pytest)
- MLP trained on two moons to 100% accuracy

## Quick start
    pip install -r requirements.txt
    python -m pytest
    python -m examples.moons

## Roadmap
- [ ] Vectorized Tensor engine (NumPy)
- [ ] Optimizers: SGD with momentum, Adam
- [ ] MNIST

## Acknowledgements
Built while studying [micrograd](https://github.com/karpathy/micrograd) by Andrej Karpathy.