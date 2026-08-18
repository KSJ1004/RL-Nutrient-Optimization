##################  Causal analysis: XGBoost + SHAP  #################################
import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import optuna
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error

# =============================================================
# Load data
# =============================================================
data = pd.read_csv('HAW_all_data.csv')
y = data["Cyano"]  # dependent variable: cyanobacterial cell count

# NOTE ON SITE LABELS (aligned with the manuscript):
#   Code column  ->  Manuscript label
#     DG         ->  HC   (Nakdong mainstream)
#     GRC4       ->  GNC
#   The other five sites keep their labels (HG, TPC, SBC, NG, GSC).
#
# 21 input variables: discharge (Q), TN load, TP load for the mainstream (HC)
# and six tributaries (HG, TPC, SBC, NG, GSC, GNC).
selected_features = [
    "NG7_Q", "NG7_TN_LD", "NG7_TP_LD",
    "SBC_Q", "SBC_TN_LD", "SBC_TP_LD",
    "TPC2_Q", "TPC2_TN_LD", "TPC2_TP_LD",
    "HG6_Q", "HG6_TN_LD", "HG6_TP_LD",
    "DG_Q", "DG_TN_LD", "DG_TP_LD",        # DG = HC (mainstream)
    "GRC4_Q", "GRC4_TN_LD", "GRC4_TP_LD",  # GRC4 = GNC
    "GSC_Q", "GSC_TN_LD", "GSC_TP_LD"
]
X = data[selected_features]

# Rename columns to manuscript labels for reporting / SHAP plots
rename_map = {
    "DG_Q": "HC_Q", "DG_TN_LD": "HC_TN_LD", "DG_TP_LD": "HC_TP_LD",
    "GRC4_Q": "GNC_Q", "GRC4_TN_LD": "GNC_TN_LD", "GRC4_TP_LD": "GNC_TP_LD",
    "HG6_Q": "HG_Q", "HG6_TN_LD": "HG_TN_LD", "HG6_TP_LD": "HG_TP_LD",
    "TPC2_Q": "TPC_Q", "TPC2_TN_LD": "TPC_TN_LD", "TPC2_TP_LD": "TPC_TP_LD",
    "NG7_Q": "NG_Q", "NG7_TN_LD": "NG_TN_LD", "NG7_TP_LD": "NG_TP_LD",
}
X_labeled = X.rename(columns=rename_map)

n_samples, n_features = X.shape  # for Adjusted R2


# =============================================================
# Hyperparameter optimization via Bayesian optimization (Optuna)
#   (manuscript: XGBoost tuned with Bayesian optimization)
# =============================================================
N_TRIALS = 50


def objective(trial):
    params = {
        "objective": "reg:squarederror",
        "verbosity": 0,
        "max_depth": trial.suggest_int("max_depth", 3, 7),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "n_estimators": trial.suggest_int("n_estimators", 50, 200),
        "subsample": trial.suggest_float("subsample", 0.8, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.8, 1.0),
    }
    # 3-fold cross-validation (negative MSE -> minimize MSE)
    from sklearn.model_selection import cross_val_score
    model = xgb.XGBRegressor(**params)
    scores = cross_val_score(model, X, y, scoring="neg_mean_squared_error", cv=3)
    return -scores.mean()  # minimize MSE


study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=N_TRIALS)

best_params = study.best_params
print("Best Parameters:", best_params)
print("Best Score (MSE):", study.best_value)

# =============================================================
# Fit optimized model and evaluate (RMSE, Adj. R2)
# =============================================================
optimized_model = xgb.XGBRegressor(
    **best_params, objective="reg:squarederror", verbosity=0
)
optimized_model.fit(X, y)

y_pred = optimized_model.predict(X)
r2 = r2_score(y, y_pred)
adj_r2 = 1 - (1 - r2) * (n_samples - 1) / (n_samples - n_features - 1)
rmse = np.sqrt(mean_squared_error(y, y_pred))

print("R2:", round(r2, 3))
print("Adjusted R2:", round(adj_r2, 3))
print("RMSE:", round(rmse, 3))

# =============================================================
# SHAP analysis
# =============================================================
explainer = shap.Explainer(optimized_model, X)
shap_values = explainer(X)

# Relabel feature names to manuscript labels for the plot
shap_values.feature_names = list(X_labeled.columns)

shap.summary_plot(shap_values, X_labeled)
