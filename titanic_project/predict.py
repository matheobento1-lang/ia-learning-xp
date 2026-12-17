"""Charge model.joblib et génère predictions.csv au format Kaggle."""
import joblib
import pandas as pd

import features  # noqa: F401  (nécessaire pour charger le transformateur FeatureEngineering)

model = joblib.load("model.joblib")
test = pd.read_csv("data/test.csv")

predictions = pd.DataFrame({
    "PassengerId": test["PassengerId"],
    "Survived": model.predict(test).astype(int),
})
predictions.to_csv("predictions.csv", index=False)
print(f"{len(predictions)} prédictions écrites dans predictions.csv")
print(f"Taux de survie prédit : {predictions['Survived'].mean():.1%}")
print(predictions.head())
