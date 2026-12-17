import joblib

ESPECES = ["setosa", "versicolor", "virginica"]

# Chargez le modèle sauvegardé
model = joblib.load("model.joblib")


def predire_espece(caracteristiques):
    prediction = model.predict([caracteristiques])[0]
    return ESPECES[int(prediction)]


print(predire_espece([5.1, 3.5, 1.4, 0.2]))
