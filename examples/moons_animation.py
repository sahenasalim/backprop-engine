import random
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from sklearn.datasets import make_moons
from backprop_engine.nn import MLP

random.seed(1337)
X, y = make_moons(n_samples=100, noise=0.1, random_state=1337)
X = X.tolist()
y = (y * 2 - 1).tolist()
model = MLP(2, [16, 16, 1])


def loss_fn():
    scores = [model(x) for x in X]
    losses = [(1 + -yi * s).relu() for yi, s in zip(y, scores)]
    data_loss = sum(losses) * (1.0 / len(losses))
    reg_loss = 1e-4 * sum(p * p for p in model.parameters())
    acc = sum((yi > 0) == (s.data > 0) for yi, s in zip(y, scores)) / len(y)
    return data_loss + reg_loss, acc


xs = [i * 0.15 for i in range(-10, 18)]
ys = [j * 0.15 for j in range(-7, 11)]

def snapshot():
    return [[model([gx, gy]).data for gx in xs] for gy in ys]


frames = []
for step in range(100):
    loss, acc = loss_fn()
    if step % 5 == 0 or step == 99:
        frames.append((step, loss.data, acc, snapshot()))

    model.zero_grad()
    loss.backward()
    lr = 1.0 - 0.9 * step / 100
    for p in model.parameters():
        p.data -= lr * p.grad

fig, ax = plt.subplots(figsize=(6, 4.5))

def draw(i):
    step, loss, acc, grid = frames[i]
    ax.clear()
    ax.contourf(xs, ys, grid, levels=[-1e9, 0, 1e9],
                colors=["#f4a3a8", "#a3b8e0"], alpha=0.7)
    ax.scatter([p[0] for p in X], [p[1] for p in X], c=y,
               cmap=plt.cm.Spectral, edgecolors="k", s=25)
    ax.set_title(f"step {step}   loss {loss:.3f}   accuracy {acc:.0%}")

anim = FuncAnimation(fig, draw, frames=len(frames))
anim.save("examples/moons_training.gif", writer=PillowWriter(fps=4))
print("saved examples/moons_training.gif")