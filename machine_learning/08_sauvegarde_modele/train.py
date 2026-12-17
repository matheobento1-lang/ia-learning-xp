import joblib
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline

X, y = load_iris(return_X_y=True)

# 1-3. Créez le pipeline 'model' et entraînez-le sur l'ensemble des données
model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
model.fit(X, y)

# 4. Sauvegardez le pipeline entraîné dans model.joblib
joblib.dump(model, "model.joblib")
print("Modèle sauvegardé dans model.joblib")
