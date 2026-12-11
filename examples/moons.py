import random
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from backprop_engine.nn import MLP

random.seed(1337)

# data
X, y = make_moons(n_samples=100, noise=0.1, random_state=1337)
X = X.tolist()
y = (y * 2 - 1).tolist()

# model
model = MLP(2, [16, 16, 1])
print("parameters:", len(model.parameters()))

def loss_fn():
    scores = [model(x) for x in X]

    losses = [(1 + -yi * s).relu() for yi, s in zip(y, scores)]
    data_loss = sum(losses) * (1.0 / len(losses))

    reg_loss = 1e-4 * sum(p * p for p in model.parameters())

    accuracy = sum((yi > 0) == (s.data > 0) for yi, s in zip(y, scores)) / len(y)

    return data_loss + reg_loss, accuracy

# training
losses = []
for step in range(100):
    loss, acc = loss_fn()

    model.zero_grad()
    loss.backward()

    lr = 1.0 - 0.9 * step / 100
    for p in model.parameters():
        p.data -= lr * p.grad

    losses.append(loss.data)
    if step % 10 == 0:
        print(f"step {step:3d}  loss {loss.data:.4f}  accuracy {acc:.0%}")

# plot 1: loss over time
plt.figure()
plt.plot(losses)
plt.xlabel("step"); plt.ylabel("loss"); plt.title("Training loss")
plt.savefig("examples/moons_loss.png")

# plot 2: decision boundary
xs = [i * 0.1 for i in range(-15, 26)]      # x from -1.5 to 2.5
ys = [j * 0.1 for j in range(-10, 16)]      # y from -1.0 to 1.5
grid = [[1 if model([gx, gy]).data > 0 else -1 for gx in xs] for gy in ys]

plt.figure()
plt.contourf(xs, ys, grid, cmap=plt.cm.Spectral, alpha=0.6)
plt.scatter([p[0] for p in X], [p[1] for p in X], c=y, cmap=plt.cm.Spectral, edgecolors="k")
plt.title("Decision boundary")
plt.savefig("examples/moons_boundary.png")
print("saved plots to examples/")