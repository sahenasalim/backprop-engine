import time
import numpy as np
import torch
import matplotlib.pyplot as plt

from backprop_engine.nn import MLP
from backprop_engine.tensor_nn import Linear, ReLU, Sequential
from examples.mnist_data import load_mnist

X_train, _, _, _ = load_mnist()


def time_scalar(n_images=2):
    model = MLP(784, [128, 10])
    start = time.perf_counter()
    for x in X_train[:n_images]:
        out = model(x.tolist())
        loss = sum(o * o for o in out)
        model.zero_grad()
        loss.backward()
    return (time.perf_counter() - start) / n_images


def time_tensor(batch=128, repeats=20):
    model = Sequential(Linear(784, 128), ReLU(), Linear(128, 10))
    xb = X_train[:batch]

    def step():
        out = model(xb)
        loss = (out * out).sum()
        model.zero_grad()
        loss.backward()

    step()                                     # warm-up
    start = time.perf_counter()
    for _ in range(repeats):
        step()
    return (time.perf_counter() - start) / (repeats * batch)


def time_torch(batch=128, repeats=20):
    model = torch.nn.Sequential(
        torch.nn.Linear(784, 128), torch.nn.ReLU(), torch.nn.Linear(128, 10)
    ).double()
    xb = torch.tensor(X_train[:batch])

    def step():
        out = model(xb)
        loss = (out * out).sum()
        model.zero_grad()
        loss.backward()

    step()                                     # warm-up
    start = time.perf_counter()
    for _ in range(repeats):
        step()
    return (time.perf_counter() - start) / (repeats * batch)


print("timing scalar engine (this takes a little while)...")
scalar = time_scalar()
print("timing tensor engine...")
tensor = time_tensor()
print("timing PyTorch...")
pytorch = time_torch()

print("\nTime per image (forward + backward), MLP 784 → 128 → 10")
print(f"  scalar Value engine:  {scalar * 1e3:10.1f} ms")
print(f"  Tensor engine:        {tensor * 1e3:10.4f} ms   ({scalar / tensor:,.0f}x faster than scalar)")
print(f"  PyTorch:              {pytorch * 1e3:10.4f} ms   ({tensor / pytorch:.1f}x faster than Tensor)")

# bar chart, log scale because the differences are huge
names = ["scalar Value", "Tensor", "PyTorch"]
times = [scalar * 1e3, tensor * 1e3, pytorch * 1e3]
plt.figure(figsize=(6, 4))
plt.bar(names, times, color=["#d95f5f", "#4a90d9", "#7a7a7a"])
plt.yscale("log")
plt.ylabel("ms per image (log scale)")
plt.title("Training step time per image, MLP 784→128→10")
plt.ylim(top=max(times) * 5)                      
for i, t in enumerate(times):
    plt.text(i, t, f"{t:,.4g} ms", ha="center", va="bottom")   
plt.savefig("examples/benchmark.png", dpi=120, bbox_inches="tight")
print("saved examples/benchmark.png")