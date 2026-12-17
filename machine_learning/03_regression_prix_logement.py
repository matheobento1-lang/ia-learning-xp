import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.DataFrame({
    "surface": [
        20, 25, 30, 35, 40, 45, 50, 55,
        60, 65, 70, 75, 80, 85, 90, 100
    ],
    "prix": [
        105000, 128000, 155000, 170000,
        205000, 218000, 255000, 278000,
        295000, 330000, 345000, 380000,
        395000, 425000, 460000, 495000
    ]
})

# 1. Représentez graphiquement les données
plt.scatter(df["surface"], df["prix"])
plt.xlabel("Surface (m²)")
plt.ylabel("Prix (€)")
plt.title("Prix en fonction de la surface")

# 2. Identifiez les features X et la cible y
X = df[["surface"]]
y = df["prix"]

# 3. Séparez en ensembles d'entraînement et de test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# 4. Instanciez un modèle LinearRegression
model = LinearRegression()

# 5. Entraînez le modèle
model.fit(X_train, y_train)

# 6. Effectuez des prédictions sur les données de test
y_pred = model.predict(X_test)

# 7. Affichez les coefficients du modèle
print("Coefficient :", model.coef_)
print("Intercept :", model.intercept_)

# 8. Prédisez le prix d'un logement de 72 m²
prix_72 = model.predict(pd.DataFrame({"surface": [72]}))[0]
print("Prix estimé pour 72 m² :", prix_72)

# 9. Représentez la droite de régression
plt.plot(df["surface"], model.predict(df[["surface"]]), color="red", label="Régression linéaire")
plt.legend()
plt.show()

# 10. Calculez la MAE et le R²
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("MAE :", mae)
print("R² :", r2)
