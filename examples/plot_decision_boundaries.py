"""Draw the decision boundary of each from-scratch classifier on two toy datasets.

Run: python examples/plot_decision_boundaries.py   (needs matplotlib, scikit-learn)
Writes docs/decision_boundaries.png
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_circles, make_moons

from mlscratch import (
    DecisionTreeClassifier,
    GaussianNB,
    KNNClassifier,
    LinearSVC,
    LogisticRegression,
    MLPClassifier,
    RandomForestClassifier,
)
from mlscratch.metrics import accuracy_score

models = {
    "Lojistik regresyon": lambda: LogisticRegression(),
    "Doğrusal SVM": lambda: LinearSVC(random_state=0),
    "Naive Bayes": lambda: GaussianNB(),
    "kNN (k=15)": lambda: KNNClassifier(k=15),
    "Karar ağacı": lambda: DecisionTreeClassifier(max_depth=6),
    "Random forest": lambda: RandomForestClassifier(n_estimators=50, max_depth=6, random_state=0),
    "MLP": lambda: MLPClassifier(hidden_layer_sizes=(32, 32), n_epochs=400, random_state=0),
}
datasets = {
    "moons": make_moons(n_samples=300, noise=0.25, random_state=0),
    "circles": make_circles(n_samples=300, noise=0.12, factor=0.45, random_state=0),
}

fig, axes = plt.subplots(len(datasets), len(models), figsize=(2.6 * len(models), 2.8 * len(datasets)))
for r, (dname, (X, y)) in enumerate(datasets.items()):
    X = (X - X.mean(0)) / X.std(0)
    xx, yy = np.meshgrid(np.linspace(X[:, 0].min() - .5, X[:, 0].max() + .5, 200),
                         np.linspace(X[:, 1].min() - .5, X[:, 1].max() + .5, 200))
    grid = np.c_[xx.ravel(), yy.ravel()]
    for c, (mname, make) in enumerate(models.items()):
        ax = axes[r, c]
        model = make().fit(X, y)
        zz = model.predict(grid).reshape(xx.shape)
        ax.contourf(xx, yy, zz, alpha=0.25, levels=[-.5, .5, 1.5], colors=["#d0473f", "#4b5bd6"])
        ax.scatter(X[:, 0], X[:, 1], c=np.where(y == 1, "#4b5bd6", "#d0473f"), s=8, linewidths=0)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{mname}\nacc={accuracy_score(y, model.predict(X)):.2f}" if r == 0
                     else f"acc={accuracy_score(y, model.predict(X)):.2f}", fontsize=9)
        if c == 0:
            ax.set_ylabel(dname)
fig.tight_layout()
out = Path(__file__).resolve().parents[1] / "docs" / "decision_boundaries.png"
fig.savefig(out, dpi=110)
print("wrote", out)
