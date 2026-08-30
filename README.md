# ML Intern Projects

Stage **Codveda Machine Learning** — 9 notebooks (3 niveaux).

Dépôt : [github.com/RayanCoder681/ml-intern-projects](https://github.com/RayanCoder681/ml-intern-projects)

## Progression (audit actuel)

| Niveau | Tâche | Objectif officiel | Statut | Notebook |
|---|---|---|---|---|
| 1 | Prétraitement | NaN, encodage, scaling, split | Partiel | [level1/task1](level1/task1/preprocess_iris.ipynb) |
| 1 | Régression linéaire | Coefficients, R², MSE | Partiel | [level1/task2](level1/task2/linear_regression.ipynb) |
| 1 | KNN | Metrics + comparer K | Partiel | [level1/task3](level1/task3/knn_classifier.ipynb) |
| 2 | Logistique | Odds, precision/recall, ROC | Quasi | [level2/task1](level2/task1/logistic_regression.ipynb) |
| 2 | Arbres | Visualiser, élaguer, F1 | Quasi | [level2/task2](level2/task2/decision_tree_classifier.ipynb) |
| 2 | K-Means | Coude, scatter, interprétation | Partiel | [level2/task3](level2/task3/k_means_clustering.ipynb) |
| 3 | Random Forest | Tuning, CV, importances | Quasi | [level3/task1](level3/task1/random_forest_classifier.ipynb) |
| 3 | SVM | Linéaire vs RBF, frontière, AUC | Partiel | [level3/task2](level3/task2/svm.ipynb) |
| 3 | Réseau de neurones | Couches, loss train/val | Atteint | [level3/task3](level3/task3/neural_network.ipynb) |

Le détail (quoi coller dans chaque notebook) : **[docs/objectifs-et-ecarts.md](docs/objectifs-et-ecarts.md)**.

## Documentation

- [docs/objectifs-et-ecarts.md](docs/objectifs-et-ecarts.md) — objectifs vs code, améliorations, extraits
- [docs/apprentissage-et-deploiement.md](docs/apprentissage-et-deploiement.md) — notions + production (si présent)

## Prétraitement

- Churn : [`level2/task1/preprocess.py`](level2/task1/preprocess.py) → `preprocess_churn()`
- Iris : [`preprocess_iris.py`](level1/task1/preprocess_iris.py) dans L1T1, L1T3, L2T2 → `preprocess_iris(...)`

```python
from preprocess import preprocess_churn
X_train, X_test, y_train, y_test, prep = preprocess_churn()
X_train_pret = prep.fit_transform(X_train)
X_test_pret = prep.transform(X_test)
```

## Jeux de données

Dossier `Data Set For Task/` (gitignoré) :

- `1) iris.csv`
- `3) Sentiment dataset.csv`
- `4) house Prediction Data Set.csv`
- `Churn Prdiction Data/churn-bigml-80.csv`

## Lancer

```bash
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow
```

Ouvrir le notebook de la tâche et exécuter les cellules dans l’ordre.


