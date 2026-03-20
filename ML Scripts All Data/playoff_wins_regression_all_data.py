"""
poisson_playoff_wins.py
───────────────────────
Count model for playoff success (total playoff wins).

Features (all seasons 2002+):
    - seed            (numeric 1‑7; NaN -> 0)
    - team_strength   (numeric rating, e.g. SRS / Elo / DVOA)
    - bye             (0 = no bye, 1 = bye)
    - strk_num        (signed win‑streak length, e.g. '3W' → +3, '2L' → ‑2)

Targets:
    y = playoff_wins  (integer 0 – 4)

The script fits:
  ▸ PoissonRegressor (+ 5‑fold CV metrics)
  ▸ optional Negative‑Binomial GLM with statsmodels (prints summary)
"""

# ── Imports ────────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error

from sklearn.linear_model import PoissonRegressor   # sklearn ≥0.23
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

# ── 1) Load & subset data ──────────────────────────────────────────────────
CSV = Path("playoff_data_injuries_added.csv")       # <‑‑ change path if needed
df  = pd.read_csv(CSV)
df  = df[df['year_x'] >= 2002].copy()

# ── 2) Feature engineering ─────────────────────────────────────────────────
def parse_strk(s):
    """Convert '2W'→+2, '3L'→‑3, NaN/other→0."""
    try:
        s = str(s).strip().upper()
        if not s or len(s) < 2:
            return 0
        num = int(s[:-1])
        return num if s[-1] == 'W' else -num
    except Exception:
        return 0

df['strk_num'] = df['strk'].apply(parse_strk)
df['seed']     = pd.to_numeric(df.get('seed'), errors='coerce').fillna(0)
df['bye']      = df.get('bye', 0).fillna(0).astype(int)

# Ensure team_strength present
if 'team_strength' not in df.columns:
    raise ValueError("Column 'team_strength' is missing! Add or rename the metric you prefer.")

FEATURES = ['seed', 'team_strength', 'bye', 'strk_num']
TARGET   = 'playoff_wins'

X = df[FEATURES]
y = df[TARGET].astype(int)          # Poisson requires non‑negative integers

# ── 3) Pre‑processor & Poisson pipeline ────────────────────────────────────
pre = ColumnTransformer(
        [('num', StandardScaler(), FEATURES)], remainder='drop')

pipe = Pipeline([
    ('prep', pre),
    ('pois', PoissonRegressor(alpha=0.0, max_iter=1000))
])

# ── 4) 5‑fold cross‑validation ─────────────────────────────────────────────
cv = KFold(n_splits=5, shuffle=True, random_state=42)

rmse_scores = np.sqrt(-cross_val_score(pipe, X, y,
                                       cv=cv, scoring='neg_mean_squared_error'))
mae_scores  = -cross_val_score(pipe, X, y,
                               cv=cv, scoring='neg_mean_absolute_error')

print("──────── Poisson 5‑fold CV ────────")
print(f"RMSE : {rmse_scores.mean():.3f}  (±{rmse_scores.std():.3f})")
print(f"MAE  : {mae_scores.mean() :.3f}  (±{mae_scores.std() :.3f})")

# ── 5) Train/test split for hold‑out diagnostics ───────────────────────────
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20,
                                          random_state=42, stratify=None)

pipe.fit(X_tr, y_tr)
y_pred = pipe.predict(X_te)

print("\n──────── Test‑set metrics ─────────")
print(f"RMSE : {np.sqrt(mean_squared_error(y_te, y_pred)):.3f}")
print(f"MAE  : {mean_absolute_error(y_te, y_pred):.3f}")

# ── 6) Feature importance (standardised coefficients) ──────────────────────
coef = pipe.named_steps['pois'].coef_
coef_series = pd.Series(coef, index=FEATURES).sort_values(ascending=False)
print("\n🔎  Standardised log‑rate coefficients:")
print(coef_series.to_string(formatter="{:+.4f}".format))

# ── 7) Optional Negative‑Binomial GLM (statsmodels) ────────────────────────
try:
    import statsmodels.api as sm

    # statsmodels needs a constant column; use scaled features to compare
    X_glm = pre.fit_transform(X, y)        # numpy array
    X_glm = sm.add_constant(X_glm, prepend=True)

    model_nb = sm.GLM(y, X_glm, family=sm.families.NegativeBinomial())
    res_nb   = model_nb.fit()

    print("\n──────── Negative‑Binomial GLM summary ────────")
    print(res_nb.summary())

except ImportError:
    print("\nInstall statsmodels to also fit a Negative‑Binomial GLM:")
    print("   pip install statsmodels")

# ── 8) (Optional) Save Poisson model to disk ───────────────────────────────
# from joblib import dump
# dump(pipe, "poisson_playoff_wins_2002plus.joblib")
