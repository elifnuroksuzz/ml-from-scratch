"""Compare each from-scratch model with its scikit-learn counterpart.

Run from the repository root:  python examples/benchmark.py
"""

import time

import numpy as np
from sklearn import ensemble, linear_model, naive_bayes, neighbors, neural_network, svm, tree
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler

import mlscratch as ms
from mlscratch.metrics import accuracy_score
from mlscratch.model_selection import train_test_split

X, y = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
sc = StandardScaler().fit(Xtr)
Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)

pairs = [
    ("Logistic regression", ms.LogisticRegression(lr=0.5, n_iter=2000), linear_model.LogisticRegression(max_iter=2000)),
    ("k-NN (k=5)", ms.KNNClassifier(k=5), neighbors.KNeighborsClassifier(5)),
    ("Gaussian naive Bayes", ms.GaussianNB(), naive_bayes.GaussianNB()),
    ("Decision tree (depth 5)", ms.DecisionTreeClassifier(max_depth=5, random_state=0),
     tree.DecisionTreeClassifier(max_depth=5, random_state=0)),
    ("Random forest (100)", ms.RandomForestClassifier(n_estimators=100, random_state=0),
     ensemble.RandomForestClassifier(100, random_state=0)),
    ("Linear SVM", ms.LinearSVC(lam=0.01, n_epochs=30, random_state=0), svm.LinearSVC()),
    ("MLP (32)", ms.MLPClassifier(hidden_layer_sizes=(32,), n_epochs=100, random_state=0),
     neural_network.MLPClassifier((32,), max_iter=500, random_state=0)),
]

print(f"Breast cancer, {len(ytr)} train / {len(yte)} test\n")
print(f"| Model | mlscratch | scikit-learn | mlscratch fit (s) |")
print(f"| :--- | ---: | ---: | ---: |")
for name, ours, ref in pairs:
    t0 = time.perf_counter()
    ours.fit(Xtr, ytr)
    dt = time.perf_counter() - t0
    ref.fit(Xtr, ytr)
    a, b = accuracy_score(yte, ours.predict(Xte)), accuracy_score(yte, ref.predict(Xte))
    print(f"| {name} | {a:.3f} | {b:.3f} | {dt:.2f} |")
