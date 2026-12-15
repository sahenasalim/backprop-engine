import os
import time
import urllib.request
import numpy as np

from backprop_engine.tensor import cross_entropy
from backprop_engine.tensor_nn import Linear, ReLU, Sequential

# ---------- data ----------
URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
PATH = "data/mnist.npz"

if not os.path.exists(PATH):
    os.makedirs("data", exist_ok=True)
    print("downloading MNIST (~11 MB)...")
    urllib.request.urlretrieve(URL, PATH)

with np.load(PATH) as f:
    X_train, y_train = f["x_train"], f["y_train"]
    X_test, y_test = f["x_test"], f["y_test"]

# 28×28 images → rows of 784, pixels scaled to 0–1
X_train = X_train.reshape(-1, 784).astype(np.float64) / 255.0
X_test = X_test.reshape(-1, 784).astype(np.float64) / 255.0
y_train = y_train.astype(np.int64)
y_test = y_test.astype(np.int64)

print("train:", X_train.shape, "test:", X_test.shape)

# ---------- model ----------
np.random.seed(0)

model = Sequential(
    Linear(784, 128),
    ReLU(),
    Linear(128, 10),
)


def accuracy(X, y):
    logits = model(X).data                   
    return (logits.argmax(axis=1) == y).mean()


# ---------- training ----------
batch_size = 128
lr = 0.1
epochs = 15

history = []                                  # test accuracy after each epoch

for epoch in range(epochs):
    start = time.time()
    order = np.random.permutation(len(X_train))       

    for i in range(0, len(X_train), batch_size):
        idx = order[i:i + batch_size]
        xb, yb = X_train[idx], y_train[idx]

        # forward
        loss = cross_entropy(model(xb), yb)

        # backward
        model.zero_grad()
        loss.backward()

        # update
        for p in model.parameters():
            p.data -= lr * p.grad

    # evaluate
    train_acc = accuracy(X_train[:10000], y_train[:10000])   
    test_acc = accuracy(X_test, y_test)
    history.append(test_acc)

    print(f"epoch {epoch + 1:2d}  loss {loss.data:.4f}  "
          f"train {train_acc:.2%}  test {test_acc:.2%}  "
          f"({time.time() - start:.1f}s)")

print(f"\nbest test accuracy: {max(history):.2%}")