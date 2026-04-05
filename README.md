# Prédiction du prix de logements - Machine Learning

## Objectif
L'objectif de ce projet est de prédire le prix de logements en fonction de caractéristiques socio-économiques et géographiques, à l'aide de modèles de machine learning supervisé.

---

## Données
Le dataset utilisé contient des informations sur des zones d'habitation en Californie, notamment :
- Le revenu médian des habitants
- Le nombre de pièces et la population
- La géolocalisation (latitude / longitude)
- La proximité de l'océan (convertie via One-Hot Encoding)

---

## Méthodologie
1. **Nettoyage des données :** Suppression des valeurs manquantes et encodage des variables catégorielles.
2. **Transformation :** Passage au logarithme népérien sur la variable cible (prix) pour stabiliser la variance.
3. **Sélectivité des modèles :** - Modèle de base (Baseline) : Régression Linéaire Multiple
   - Modèle complexe : Random Forest Regressor
4. **Optimisation :** Utilisation de Pipelines et de GridSearchCV pour trouver les hyperparamètres optimaux tout en évitant la fuite de données (Data Leakage).

---

## Résultats et Analyse
- **Régression linéaire :** $R^2 \approx 0.67$
- **Random Forest :** $R^2 \approx 0.84$

Le modèle Random Forest améliore fortement les performances en capturant des relations non linéaires. L'analyse des caractéristiques montre que :
1. Le revenu médian est le facteur prédictif principal.
2. La localisation géographique (notamment la proximité de l'océan) joue un rôle déterminant.

---

## Améliorations futures possibles
- Tester d'autres algorithmes ensemblistes (XGBoost, LightGBM).
- Pousser le Feature Engineering (ex: créer une variable `nombre_moyen_pieces_par_habitant`).
- Déployer le modèle via une API (Flask / FastAPI) ou une interface web (Streamlit).# projet-ml-housing
