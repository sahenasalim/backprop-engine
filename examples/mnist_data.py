import os
import urllib.request
import numpy as np

URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
PATH = "data/mnist.npz"


def load_mnist():
    """Return X_train, y_train, X_test, y_test with images flattened and scaled to 0–1."""
    if not os.path.exists(PATH):
        os.makedirs("data", exist_ok=True)
        print("downloading MNIST (~11 MB)...")
        urllib.request.urlretrieve(URL, PATH)

    with np.load(PATH) as f:
        X_train, y_train = f["x_train"], f["y_train"]
        X_test, y_test = f["x_test"], f["y_test"]

    X_train = X_train.reshape(-1, 784).astype(np.float64) / 255.0
    X_test = X_test.reshape(-1, 784).astype(np.float64) / 255.0
    return X_train, y_train.astype(np.int64), X_test, y_test.astype(np.int64)