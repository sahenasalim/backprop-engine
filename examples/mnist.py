import time
import numpy as np

from backprop_engine.tensor import cross_entropy
from backprop_engine.tensor_nn import Linear, ReLU, Sequential
from backprop_engine.optim import SGD
from examples.mnist_data import load_mnist

# ---------- data ----------
X_train, y_train, X_test, y_test = load_mnist()
print("train:", X_train.shape, "test:", X_test.shape)

# ---------- model ----------
np.random.seed(0)

model = Sequential(
    Linear(784, 128),
    ReLU(),
    Linear(128, 10),
)
opt = SGD(model.parameters(), lr=0.1)


def accuracy(X, y):
    logits = model(X).data
    return (logits.argmax(axis=1) == y).mean()


# ---------- training ----------
batch_size = 128
epochs = 15
history = []

for epoch in range(epochs):
    start = time.time()
    order = np.random.permutation(len(X_train))

    for i in range(0, len(X_train), batch_size):
        idx = order[i:i + batch_size]
        loss = cross_entropy(model(X_train[idx]), y_train[idx])

        opt.zero_grad()
        loss.backward()
        opt.step()

    train_acc = accuracy(X_train[:10000], y_train[:10000])
    test_acc = accuracy(X_test, y_test)
    history.append(test_acc)

    print(f"epoch {epoch + 1:2d}  loss {loss.data:.4f}  "
          f"train {train_acc:.2%}  test {test_acc:.2%}  "
          f"({time.time() - start:.1f}s)")

print(f"\nbest test accuracy: {max(history):.2%}")