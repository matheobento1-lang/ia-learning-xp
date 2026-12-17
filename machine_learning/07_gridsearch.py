from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

X, y = load_breast_cancer(return_X_y=True)

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", KNeighborsClassifier())
])

param_grid = {
    "model__n_neighbors": [3, 5, 7, 9, 11],
    "model__weights": ["uniform", "distance"],
    "model__metric": ["euclidean", "manhattan"]
}

# 1. Séparez en ensembles d'entraînement et de test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Entraînez un premier pipeline avec les paramètres par défaut
pipeline.fit(X_train, y_train)
accuracy_defaut = accuracy_score(y_test, pipeline.predict(X_test))
print("Accuracy par défaut :", accuracy_defaut)

# 3. Configurez un GridSearchCV avec 5 folds
grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring="accuracy")

# 4. Lancez la recherche sur les données d'entraînement
grid_search.fit(X_train, y_train)

# 5. Meilleurs hyperparamètres
meilleurs_parametres = grid_search.best_params_
print("Meilleurs paramètres :", meilleurs_parametres)

# 6. Meilleur score de validation croisée
meilleur_score_cv = grid_search.best_score_
print("Meilleur score CV :", meilleur_score_cv)

# 7. Meilleur modèle
meilleur_modele = grid_search.best_estimator_

# 8. Évaluez le meilleur modèle sur le test et comparez
accuracy_optimise = accuracy_score(y_test, meilleur_modele.predict(X_test))
print("Accuracy optimisée :", accuracy_optimise)
print("Gain :", accuracy_optimise - accuracy_defaut)
