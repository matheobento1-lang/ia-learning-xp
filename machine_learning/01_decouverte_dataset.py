import pandas as pd
from sklearn.datasets import load_iris

iris = load_iris()
df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)
df["target"] = iris.target

# 1. Affichez les cinq premières observations
print(df.head())

# 2. Affichez les dimensions du dataset
print(df.shape)

# 3. Identifiez les types des colonnes
print(df.dtypes)

# 4. Vérifiez la présence de valeurs manquantes
print(df.isnull().sum())

# 5. Affichez les statistiques descriptives
print(df.describe())

# 6. Nombre d'observations par classe
classes_counts = df["target"].value_counts()
print(classes_counts)

# 7. Séparez les features X de la variable cible y
X = df.drop(columns=["target"])
y = df["target"]
print(X.shape, y.shape)
