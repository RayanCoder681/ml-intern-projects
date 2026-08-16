# ML Intern Projects

Stage **Codveda Machine Learning** — notebooks Jupyter organisés en 3 niveaux (9 tâches).

Dépôt: [github.com/RayanCoder681/ml-intern-projects](https://github.com/RayanCoder681/ml-intern-projects)

## Progression

| Niveau | Tâche | Objectif officiel | Statut | Notebook |
|---|---|---|---|---|
| Level 1 | Task 1 | Prétraitement (valeurs manquantes, encodage, scaling, split) | Fait | [level1/task1/preprocess_iris.ipynb](level1/task1/preprocess_iris.ipynb) |
| Level 1 | Task 2 | Régression linéaire (coefficients, R² / MSE) | Fait | [level1/task2/linear_regression.ipynb](level1/task2/linear_regression.ipynb) |
| Level 1 | Task 3 | Classifieur KNN (accuracy, matrice de confusion, precision / recall, comparer K) | Fait | [level1/task3/knn_classifier.ipynb](level1/task3/knn_classifier.ipynb) |
| Level 2 | Task 1 | Régression logistique binaire (coefficients / odds, ROC, métriques) | Partiel | [level2/task1/logistic_regression.ipynb](level2/task1/logistic_regression.ipynb) |
| Level 2 | Task 2 | Arbres de décision (visualiser, élaguer, F1) | Incomplet | [level2/task2/decision_tree_classifier.ipynb](level2/task2/decision_tree_classifier.ipynb) |
| Level 2 | Task 3 | K-Means (scaling, elbow, scatter, interprétation) | À faire | — |
| Level 3 | Task 1 | Random Forest (tuning, CV, feature importance) | À faire | — |
| Level 3 | Task 2 | SVM (kernels, frontière de décision, AUC) | À faire | — |
| Level 3 | Task 3 | Réseau de neurones (couches, backprop, loss train / val) | À faire | — |

## Structure

```
level1/task1/   prétraitement Iris
level1/task2/   régression linéaire (prix immobiliers)
level1/task3/   classifieur KNN (Iris)
level2/task1/   régression logistique (churn)
level2/task2/   arbres de décision (Iris)
Data Set For Task/   jeux de données bruts (gitignorés)
```

## Jeux de données attendus

Placer les fichiers dans `Data Set For Task/` (dossier ignoré par git) :

- `1) iris.csv`
- `3) Sentiment dataset.csv`
- `4) house Prediction Data Set.csv`
- `Churn Prdiction Data/churn-bigml-80.csv`

## Comment utiliser

1. Ouvrir le dossier dans VS Code / Jupyter.
2. Installer les librairies déjà utilisées dans les notebooks :

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

(`requirements.txt` n’est pas encore dans le dépôt.)

3. Ouvrir le notebook de la tâche et exécuter les cellules **dans l’ordre**.

## Guide d’apprentissage et de déploiement

Le document [docs/apprentissage-et-deploiement.md](docs/apprentissage-et-deploiement.md) explique :

- les notions d’apprentissage (classification, régression, clustering) **avant** de coder ;
- la méthode concrète pour chaque **tâche restante** ;
- le chemin **entraînement → production** (exemple Iris + exemple régression : API, logs, infra).

## Reste à faire

- **Terminer Level 2 Task 1** : courbe ROC, precision, interprétation des coefficients / odds ratio.
- **Terminer Level 2 Task 2** : entraîner l’arbre, le visualiser, l’élaguer, calculer le F1 (le notebook plante encore au prétraitement).
- **Créer** Level 2 Task 3 (K-Means) et tout le Level 3 (Random Forest, SVM, réseau de neurones).
