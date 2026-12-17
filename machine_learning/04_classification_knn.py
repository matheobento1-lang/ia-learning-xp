from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

X, y = load_iris(return_X_y=True)

# 1. Séparez en ensembles d'entraînement (80%) et de test (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Créez un pipeline avec StandardScaler et KNeighborsClassifier (n_neighbors=5)
model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))

# 3. Entraînez le modèle
model.fit(X_train, y_train)

# 4. Effectuez des prédictions sur les données de test
y_pred = model.predict(X_test)

# 5. Calculez l'accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy :", accuracy)

# 6. Affichez la matrice de confusion
print(confusion_matrix(y_test, y_pred))

# 7. Affichez le rapport de classification
print(classification_report(y_test, y_pred))

# 8. Prédisez l'espèce de la nouvelle fleur
nouvelle_fleur = [[5.1, 3.5, 1.4, 0.2]]
prediction_nouvelle_fleur = model.predict(nouvelle_fleur)
print("Espèce prédite :", load_iris().target_names[prediction_nouvelle_fleur[0]])
