"""Entraîne le modèle de prédiction de survie du Titanic et le sauvegarde dans model.joblib."""
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import BINAIRES, CATEGORIELLES, NUMERIQUES, FeatureEngineering

# 1. Chargement des données
train = pd.read_csv("data/train.csv")
X = train.drop(columns=["Survived"])
y = train["Survived"]
print(f"Données d'entraînement : {X.shape[0]} passagers, taux de survie = {y.mean():.1%}")

# 2. Prétraitement (imputation, encodage, standardisation)
preprocesseur = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIQUES),
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                          OneHotEncoder(handle_unknown="ignore")), CATEGORIELLES),
    ("bin", "passthrough", BINAIRES),
])


def pipeline(modele):
    return Pipeline([("features", FeatureEngineering()),
                     ("preprocess", preprocesseur),
                     ("model", modele)])


# 3. Comparaison de modèles par validation croisée (5 folds)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
modeles = {
    "Régression logistique": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=6, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
}
print("\nComparaison des modèles (accuracy moyenne en validation croisée) :")
for nom, modele in modeles.items():
    scores = cross_val_score(pipeline(modele), X, y, cv=cv, scoring="accuracy")
    print(f"  {nom:<22} {scores.mean():.4f} (± {scores.std():.4f})")

# 4. Optimisation des hyperparamètres du Gradient Boosting
grille = {
    "model__n_estimators": [100, 200, 300],
    "model__max_depth": [2, 3, 4],
    "model__learning_rate": [0.05, 0.1],
}
recherche = GridSearchCV(pipeline(GradientBoostingClassifier(random_state=42)),
                         grille, cv=cv, scoring="accuracy", n_jobs=-1)
recherche.fit(X, y)
print(f"\nMeilleurs hyperparamètres : {recherche.best_params_}")
print(f"Meilleure accuracy en validation croisée : {recherche.best_score_:.4f}")

# 5. Sauvegarde du meilleur pipeline, réentraîné sur toutes les données
joblib.dump(recherche.best_estimator_, "model.joblib")
print("\nModèle sauvegardé dans model.joblib")
