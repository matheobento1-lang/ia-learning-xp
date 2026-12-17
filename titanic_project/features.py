"""Préparation des données communes à train.py et predict.py."""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

TITRES = {"Mr": "Mr", "Miss": "Miss", "Mrs": "Mrs", "Master": "Master",
          "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}


class FeatureEngineering(BaseEstimator, TransformerMixin):
    """Crée de nouvelles variables à partir des colonnes brutes du Titanic."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        # Titre extrait du nom (Mr, Mrs, Miss, Master, Rare)
        titre = X["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
        X["Title"] = titre.map(TITRES).fillna("Rare")
        # Taille de la famille à bord et voyage seul
        X["FamilySize"] = X["SibSp"] + X["Parch"] + 1
        X["IsAlone"] = (X["FamilySize"] == 1).astype(int)
        # Présence d'une cabine renseignée et pont (première lettre)
        X["HasCabin"] = X["Cabin"].notna().astype(int)
        X["Deck"] = X["Cabin"].str[0].fillna("U")
        # Nombre de passagers partageant le même billet
        X["TicketGroup"] = X.groupby("Ticket")["Ticket"].transform("count")
        return X


NUMERIQUES = ["Age", "Fare", "SibSp", "Parch", "FamilySize", "TicketGroup"]
CATEGORIELLES = ["Pclass", "Sex", "Embarked", "Title", "Deck"]
BINAIRES = ["IsAlone", "HasCabin"]
