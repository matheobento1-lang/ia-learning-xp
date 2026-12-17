import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.DataFrame({
    "age": [25, 32, np.nan, 45, 28, 51, 37, 22, 40, 35],
    "revenu": [
        2200, 3100, 2800, np.nan, 2500,
        4200, 3500, 1800, 3800, 2900
    ],
    "ville": [
        "Paris", "Lyon", "Paris", "Marseille", "Lyon",
        "Paris", "Marseille", "Lyon", "Paris", "Lyon"
    ],
    "achat": [0, 1, 0, 1, 0, 1, 1, 0, 1, 0]
})

# 1. Identifiez les valeurs manquantes
print(df.isnull().sum())

# 2. Séparez les features X et la cible y
X = df.drop(columns=["achat"])
y = df["achat"]

# 3. Séparez en ensembles d'entraînement et de test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# 4. Imputation des valeurs manquantes (age, revenu) par la médiane
colonnes_num = ["age", "revenu"]
imputer = SimpleImputer(strategy="median")
X_train_num = imputer.fit_transform(X_train[colonnes_num])
X_test_num = imputer.transform(X_test[colonnes_num])

# 5. Encodage de la colonne ville avec OneHotEncoder
encoder = OneHotEncoder(handle_unknown="ignore")
X_train_cat = encoder.fit_transform(X_train[["ville"]]).toarray()
X_test_cat = encoder.transform(X_test[["ville"]]).toarray()
print(encoder.get_feature_names_out())

# 6. Standardisation des colonnes age et revenu
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_num)
X_test_scaled = scaler.transform(X_test_num)
print(X_train_scaled)
print(X_test_scaled)
