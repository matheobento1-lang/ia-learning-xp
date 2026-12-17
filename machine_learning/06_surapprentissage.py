import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

X, y = make_classification(
    n_samples=500,
    n_features=20,
    n_informative=5,
    n_redundant=2,
    flip_y=0.15,
    random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

depths = [1, 2, 3, 5, 10, 20, None]

# 1-3. Pour chaque profondeur, entraînez un arbre et calculez les accuracy train/val
resultats_dict = {"profondeur": [], "accuracy_train": [], "accuracy_val": []}
for depth in depths:
    arbre = DecisionTreeClassifier(max_depth=depth, random_state=42)
    arbre.fit(X_train, y_train)
    resultats_dict["profondeur"].append(depth)
    resultats_dict["accuracy_train"].append(arbre.score(X_train, y_train))
    resultats_dict["accuracy_val"].append(arbre.score(X_val, y_val))

# 4. Stockez les résultats dans un DataFrame nommé resultats
resultats = pd.DataFrame(resultats_dict)
resultats["profondeur"] = pd.Series(depths, dtype=object)
print(resultats)

# 5. Représentez graphiquement les deux courbes
etiquettes = [str(d) for d in depths]
plt.plot(etiquettes, resultats["accuracy_train"], marker="o", label="Entraînement")
plt.plot(etiquettes, resultats["accuracy_val"], marker="o", label="Validation")
plt.xlabel("Profondeur maximale")
plt.ylabel("Accuracy")
plt.title("Accuracy en fonction de la profondeur de l'arbre")
plt.legend()
plt.show()

# 6. Identifiez la profondeur offrant le meilleur compromis
meilleure_profondeur = resultats.loc[resultats["accuracy_val"].idxmax(), "profondeur"]
print("Meilleure profondeur :", meilleure_profondeur)
