"""
count_regression.py
────────────────────
Option 2 implementation: model (Poisson or NegBin) to predict
*number of playoff wins* based on rest / injuries / seed / bye et al.

Author: ChatGPT · 2025‑04‑18
"""
# ───────────── Imports ─────────────
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import (
    StratifiedKFold, train_test_split, GridSearchCV, cross_val_predict
)
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, mean_poisson_deviance
)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
from sklearn.linear_model import PoissonRegressor

import warnings
warnings.filterwarnings("ignore")           # statsmodels can be chatty

# ───────────── 1) Load & pre‑process data ─────────────
DATA_PATH = Path("playoff_data_injuries_added.csv")        # adjust if needed
df = pd.read_csv(DATA_PATH)

# ---- filter to seasons where injury & "rested" data are reliable ----
df_ct = df[(df['year_x'] >= 2009) & (df['seeding_impact'] == 'N')].copy()

# ---- Outcome: playoff wins (integer) ----
df_ct['playoff_wins'] = pd.to_numeric(df_ct['playoff_wins'], errors='coerce').fillna(0).astype(int)

# ---- basic feature set ----
feat_num = ['seed', 'new_injury_count', 'team_strength']      # numeric
feat_cat = ['rested', 'bye','double_bye']                                  # binary / categorical (0/1)

# fill in missing columns if they don’t exist
for col in feat_num + feat_cat:
    if col not in df_ct.columns:
        df_ct[col] = 0

# ---- design matrices ----
X = df_ct[feat_num + feat_cat].copy()
y = df_ct['playoff_wins']

# preprocessing: scale numeric vars; leave binaries untouched
preproc = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), feat_num),
        ("cat", "passthrough",     feat_cat)
    ]
)

# ───────────── 2) Quick dispersion check ─────────────
mean_wins = y.mean()
var_wins  = y.var(ddof=0)
overdispersed = var_wins > mean_wins * 1.5   # crude rule‑of‑thumb
print(f"Mean playoff wins: {mean_wins:.3f} | Variance: {var_wins:.3f}")
print("Over‑dispersion detected – will prefer Negative Binomial" if overdispersed
      else "Variance close to mean – Poisson likely sufficient")

# ───────────── 3) Poisson model with α‑tuning ─────────────
poisson_pipe = Pipeline(
    steps=[
        ("prep", preproc),
        ("mdl",  PoissonRegressor(max_iter=500))
    ]
)

param_grid = {
    "mdl__alpha": [0.0, 0.001, 0.01, 0.1, 1.0]    # α=0→no regularisation
}

cv_splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
stratify_labels = (y == 0).astype(int)            # 1 = zero‑wins, 0 = ≥1 win

print("\n🔧  Grid‑searching Poisson α …")
gs_poiss = GridSearchCV(
    poisson_pipe,
    param_grid=param_grid,
    scoring="neg_mean_poisson_deviance",
    cv=cv_splitter.split(X, stratify_labels),
    n_jobs=-1,
    verbose=0
)
gs_poiss.fit(X, y)
best_poiss = gs_poiss.best_estimator_
print(f"Best α = {gs_poiss.best_params_['mdl__alpha']} | "
      f"CV Poisson deviance = {-gs_poiss.best_score_:.4f}")

# ───────────── 4) If over‑dispersed → Negative Binomial ─────────────
if overdispersed:
    import statsmodels.api as sm
    # statsmodels expects a full matrix incl. intercept
    X_sm = sm.add_constant(X, prepend=True)
    nb_model = sm.GLM(
        y, X_sm,
        family=sm.families.NegativeBinomial(alpha=1.0)  # α will be estimated
    ).fit(maxiter=200, method='newton')
    print("\n📄  Negative‑Binomial summary:")
    print(nb_model.summary())
    final_model = ("statsmodels_NB", nb_model)
else:
    final_model = ("sklearn_Poisson", best_poiss)

# ───────────── 5) Cross‑validated prediction diagnostics ─────────────
print("\n📊  5‑fold CV diagnostics for the chosen model …")

if final_model[0] == "sklearn_Poisson":
    y_pred  = cross_val_predict(best_poiss, X, y,
                                cv=cv_splitter.split(X, stratify_labels))
else:
    # statsmodels GLM does not plug into cross_val_predict readily → manual loop
    y_pred = np.zeros_like(y, dtype=float)
    for train_idx, test_idx in cv_splitter.split(X, stratify_labels):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr       = y.iloc[train_idx]
        # fit NB on train
        m = sm.GLM(y_tr,
                   sm.add_constant(X_tr, prepend=True),
                   family=sm.families.NegativeBinomial()).fit(maxiter=200)
        y_pred[test_idx] = m.predict(sm.add_constant(X_te, prepend=True))

cv_dev  = mean_poisson_deviance(y, y_pred)
rmse    = mean_squared_error(y, y_pred, squared=False)
mae     = mean_absolute_error(y, y_pred)

print(f"Mean Poisson deviance : {cv_dev:.4f}")
print(f"RMSE                  : {rmse:.4f}")
print(f"MAE                   : {mae:.4f}")

# ───────────── 6) Permutation importance (sklearn only) ─────────────
if final_model[0] == "sklearn_Poisson":
    print("\n🔄  Permutation importance (50 repeats)…")
    perm = permutation_importance(
        best_poiss, X, y,
        n_repeats=50,
        random_state=42,
        scoring="neg_mean_poisson_deviance"
    )
    imp = pd.DataFrame({
        "feature": X.columns,
        "mean_drop_deviance": -perm.importances_mean,         # flip sign
        "std": perm.importances_std
    }).sort_values(by="mean_drop_deviance", ascending=False)

    print(imp.to_string(index=False, formatters={
        "mean_drop_deviance": "{:.4f}".format,
        "std":                "{:.4f}".format
    }))

    # quick bar plot
    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 4))
        plt.bar(imp['feature'], imp['mean_drop_deviance'],
                yerr=imp['std'], capsize=4)
        plt.xticks(rotation=45, ha="right")
        plt.ylabel("↑ deviance when shuffled")
        plt.title("Permutation importance – Poisson model")
        plt.tight_layout()
        plt.show()
    except Exception as e:
        print("Skipping importance plot:", e)

# ───────────── 7) Save / serialize model (optional) ─────────────
# from joblib import dump
# if final_model[0] == "sklearn_Poisson":
#     dump(best_poiss, "best_poisson_rest_vs_rust.joblib")
# else:
#     nb_model.save("best_NB_rest_vs_rust.pkl")

print("\n✅  Count‑regression pipeline finished.")
print("   Use predictions to simulate alternate scenarios (e.g., flip 'rested').")
