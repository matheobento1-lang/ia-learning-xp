from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import pandas as pd
import time

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000)
    ),
    "KNN": make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=5)
    ),
    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        random_state=42
    )
}

# 1. Pour chaque modèle, calculez accuracy_cv, f1_macro_cv et temps_entrainement
resultats_dict = {}
for nom, modele in models.items():
    accuracy_cv = cross_val_score(modele, X_train, y_train, cv=5, scoring="accuracy").mean()
    f1_macro_cv = cross_val_score(modele, X_train, y_train, cv=5, scoring="f1_macro").mean()
    debut = time.time()
    modele.fit(X_train, y_train)
    temps_entrainement = time.time() - debut
    resultats_dict[nom] = {
        "accuracy_cv": accuracy_cv,
        "f1_macro_cv": f1_macro_cv,
        "temps_entrainement": temps_entrainement
    }

# 2. Stockez les résultats dans un DataFrame nommé resultats
resultats = pd.DataFrame.from_dict(resultats_dict, orient="index")
print(resultats)

# 3. Identifiez le nom du meilleur modèle (meilleure accuracy_cv)
meilleur_modele = resultats["accuracy_cv"].idxmax()
print("Meilleur modèle :", meilleur_modele)

# 4. Entraînez ce modèle sur X_train/y_train et évaluez-le sur X_test/y_test
modele_final = models[meilleur_modele]
modele_final.fit(X_train, y_train)
accuracy_test = accuracy_score(y_test, modele_final.predict(X_test))
print("Accuracy sur le test :", accuracy_test)
