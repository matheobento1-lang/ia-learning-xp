# Titanic — Prédiction de la survie des passagers

Projet réalisé dans le cadre de l'exercice 9 « Challenge Machine Learning » (compétition Kaggle [Titanic](https://www.kaggle.com/competitions/titanic/)).

Objectif : prédire si un passager du Titanic a survécu (`Survived` = 1) ou non (`Survived` = 0) à partir des informations disponibles (classe, sexe, âge, famille à bord, billet, cabine, port d'embarquement…).

## Structure

```
titanic_project/
├── data/
│   ├── train.csv        # données d'entraînement Kaggle (891 passagers, avec la cible Survived)
│   └── test.csv         # données de test Kaggle (418 passagers, sans la cible)
├── features.py          # création des nouvelles variables (partagé par train.py et predict.py)
├── train.py             # entraînement, comparaison de modèles, optimisation, sauvegarde
├── predict.py           # chargement du modèle et génération des prédictions
├── model.joblib         # pipeline entraîné (prétraitement + modèle)
├── predictions.csv      # prédictions au format Kaggle (PassengerId,Survived)
├── requirements.txt
└── README.md
```

## Utilisation

```bash
pip install -r requirements.txt
python train.py      # entraîne le modèle et crée model.joblib
python predict.py    # crée predictions.csv à partir de data/test.csv
```

## Démarche

1. **Exploration** : 891 passagers, taux de survie de 38,4 %. Des valeurs manquent pour `Age` (≈ 20 %), `Cabin` (≈ 77 %) et `Embarked` (2 passagers).
2. **Création de variables** (`features.py`) :
   - `Title`, extrait du nom (Mr, Mrs, Miss, Master, Rare) : il résume le sexe, l'âge et le statut social ;
   - `FamilySize` = SibSp + Parch + 1 et `IsAlone` ;
   - `HasCabin` (cabine renseignée ou non) et `Deck` (pont, première lettre de la cabine) ;
   - `TicketGroup` (nombre de passagers voyageant avec le même billet).
3. **Prétraitement** dans un `Pipeline` scikit-learn : imputation par la médiane (numériques) ou la valeur la plus fréquente (catégorielles), standardisation (`StandardScaler`) et encodage one-hot (`OneHotEncoder`). Le prétraitement est appris uniquement sur les données d'entraînement de chaque fold, ce qui évite les fuites de données.
4. **Comparaison de modèles** par validation croisée stratifiée à 5 folds (accuracy) :

| Modèle | Accuracy CV |
|---|---|
| Régression logistique | 0,8260 |
| Random Forest | 0,8316 |
| Gradient Boosting (paramètres par défaut) | 0,8305 |

5. **Optimisation** du Gradient Boosting avec `GridSearchCV` (n_estimators, max_depth, learning_rate) : meilleurs paramètres `n_estimators=100`, `max_depth=4`, `learning_rate=0.1`, avec une **accuracy de 0,8395 en validation croisée**.
6. **Sauvegarde** du pipeline complet (prétraitement + modèle) dans `model.joblib`, puis génération de `predictions.csv` (418 lignes, taux de survie prédit de 37,6 %).

## Résultats et limites

- Accuracy attendue d'environ 84 % (validation croisée). Le score réel sur le classement Kaggle peut être un peu plus bas, car le jeu de test est petit et sa distribution légèrement différente.
- Les variables les plus déterminantes sont le sexe et le titre, la classe du billet, le prix du billet et la taille de la famille (« les femmes et les enfants d'abord »).
- Pistes d'amélioration : imputer l'âge selon le titre, essayer d'autres modèles (XGBoost, SVM, stacking) et analyser les erreurs du modèle.
