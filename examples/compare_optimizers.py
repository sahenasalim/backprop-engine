import time
import numpy as np
import matplotlib.pyplot as plt

from backprop_engine.tensor import cross_entropy
from backprop_engine.tensor_nn import Linear, ReLU, Sequential
from backprop_engine.optim import SGD, Adam
from examples.mnist_data import load_mnist

X_train, y_train, X_test, y_test = load_mnist()


def train(make_optimizer, epochs=10, batch_size=128):
    np.random.seed(0)                        # same weights and shuffles for every run
    model = Sequential(Linear(784, 128), ReLU(), Linear(128, 10))
    opt = make_optimizer(model.parameters())

    history = []
    for epoch in range(epochs):
        order = np.random.permutation(len(X_train))
        for i in range(0, len(X_train), batch_size):
            idx = order[i:i + batch_size]
            loss = cross_entropy(model(X_train[idx]), y_train[idx])

            opt.zero_grad()
            loss.backward()
            opt.step()

        acc = (model(X_test).data.argmax(axis=1) == y_test).mean()
        history.append(acc)
        print(f"  epoch {epoch + 1:2d}  test {acc:.2%}")
    return history


runs = {
    "SGD (lr=0.1)":                 lambda p: SGD(p, lr=0.1),
    "SGD + momentum (lr=0.01)":     lambda p: SGD(p, lr=0.01, momentum=0.9),
    "Adam (lr=0.001)":              lambda p: Adam(p, lr=0.001),
}

results = {}
for name, make_opt in runs.items():
    print(name)
    start = time.time()
    results[name] = train(make_opt)
    print(f"  best {max(results[name]):.2%}  ({time.time() - start:.0f}s)\n")

# plot
plt.figure(figsize=(7, 4.5))
for name, history in results.items():
    plt.plot(range(1, len(history) + 1), [a * 100 for a in history], marker="o", label=name)
plt.xlabel("epoch")
plt.ylabel("test accuracy (%)")
plt.title("MNIST: optimizer comparison (same model, same data)")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("examples/optimizer_comparison.png", dpi=120, bbox_inches="tight")
print("saved examples/optimizer_comparison.png")