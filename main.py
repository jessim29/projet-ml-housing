import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error


# =========================
# 1. Chargement des données
# =========================
data = pd.read_csv('housing.csv')

# Suppression des valeurs manquantes
data = data.dropna()

# One-Hot Encoding de la variable catégorielle 'ocean_proximity'
data = pd.get_dummies(data, columns=["ocean_proximity"], drop_first=True)

# =========================
# 2. Préparation des données
# =========================
X = data.drop("median_house_value", axis=1)
y = np.log(data["median_house_value"])  # transformation pour stabiliser les valeurs

# Split train / test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Normalisation (utile pour certains modèles comme la régression linéaire)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# =========================
# 3. Modèle 1 : Régression linéaire (baseline)
# =========================
lin_reg = LinearRegression()
lin_reg.fit(X_train_scaled, y_train)

y_pred_lin = lin_reg.predict(X_test_scaled)

mse_lin = mean_squared_error(y_test, y_pred_lin)
r2_lin = r2_score(y_test, y_pred_lin)


from sklearn.model_selection import GridSearchCV

# =========================
# 4. Modèle 2 : Random Forest + GridSearch + Pipeline
# =========================

pipeline_rf = Pipeline([
    ('scaler', StandardScaler()),
    ('rf', RandomForestRegressor(random_state=42))
])

param_grid = {
    "rf__n_estimators": [50, 100],
    "rf__max_depth": [None, 10, 20],
    "rf__min_samples_split": [2, 5]
}

grid = GridSearchCV(
    pipeline_rf,
    param_grid,
    cv=3,
    scoring="r2",
    n_jobs=-1  # utilise tous les coeurs du CPU
)

grid.fit(X_train, y_train)

# Meilleur modèle
best_rf_pipeline = grid.best_estimator_

# Prédictions
y_pred_rf = best_rf_pipeline.predict(X_test)

# Scores
mse_rf = mean_squared_error(y_test, y_pred_rf)
r2_rf = r2_score(y_test, y_pred_rf)

print("\n=== Meilleurs paramètres Random Forest ===")
print(grid.best_params_)

# Inversion du logarithme pour revenir aux prix en dollars réels
y_test_dollars = np.exp(y_test)
y_pred_rf_dollars = np.exp(y_pred_rf)

# Calcul de l'erreur absolue moyenne (MAE)
mae_dollars = mean_absolute_error(y_test_dollars, y_pred_rf_dollars)
# Calcul de la RMSE
rmse_dollars = np.sqrt(mean_squared_error(y_test_dollars, y_pred_rf_dollars))
# =========================
# 5. Résultats
# =========================
print("=== Résultats ===")
print(f"Linear Regression -> MSE: {mse_lin:.2f}, R2: {r2_lin:.2f}")
print(f"Random Forest     -> MSE: {mse_rf:.2f}, R2: {r2_rf:.2f}")
print(f"MAE: {mae_dollars:.2f} $")
print(f"RMSE: {rmse_dollars:.2f} $")
# =========================
# 6. Importance des variables
# =========================
importances = best_rf_pipeline.named_steps['rf'].feature_importances_
features = X.columns

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

print("\n=== Importance des variables ===")
print(importance_df)


# =========================
# 7. Visualisation
# =========================
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred_rf, alpha=0.2)

plt.xlabel("Valeurs réelles (log)")
plt.ylabel("Prédictions (log)")
plt.title("Random Forest : Prédictions vs Réalité")

# Ligne parfaite
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red"
)

plt.show()

# =========================
# Graphique importance des variables
# =========================
plt.figure(figsize=(10, 6))

# Trier les importances
sorted_idx = np.argsort(importances)

plt.barh(range(len(sorted_idx)), importances[sorted_idx])
plt.yticks(range(len(sorted_idx)), features[sorted_idx])

plt.xlabel("Importance")
plt.title("Importance des variables (Random Forest)")

plt.show()