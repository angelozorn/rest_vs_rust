
# ───────────── Imports ─────────────
import pandas as pd
import numpy as np
from pathlib import Path
import mord

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, mean_absolute_error, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance

# Ordered‑logit from the tiny mord package
try:
    from mord import LogisticIT        # Logistic (Increasing Thresholds)
except ImportError as e:
    raise SystemExit(
        "❌  The package 'mord' is required.  Install with:\n"
        "    pip install mord\n"
        "and re‑run this script."
    )

# Extra metric – quadratic weighted kappa
def quadratic_weighted_kappa(y_true, y_pred, n_cat):
    """Cohen's quadratic‑weighted κ for ordinal categories 0..n_cat‑1."""
    cm = confusion_matrix(y_true, y_pred, labels=range(n_cat)).astype(float)
    n = cm.sum()
    # weight matrix
    W = np.zeros_like(cm)
    for i in range(n_cat):
        for j in range(n_cat):
            W[i, j] = ((i - j) ** 2) / ((n_cat - 1) ** 2)
    # histograms
    act_hist = cm.sum(axis=1)
    pred_hist = cm.sum(axis=0)
    E = np.outer(act_hist, pred_hist) / n
    kappa = 1 - ( (W * cm).sum() / (W * E).sum() )
    return kappa


# ───────────── 1) Load & prepare data ─────────────
DATA_PATH = Path("playoff_data_injuries_added.csv")     # adjust if needed
df = pd.read_csv(DATA_PATH)

# ---- use seasons with reliable injury/rest data ----
df = df[(df['year_x'] >= 2009) & (df['seeding_impact'] == 'N')].copy()
# We also EXCLUDE teams that rested starters (as in earlier steps)
df = df[df['rested'] == 0].copy()

# ---- target: deepest_round ordinal ----
def map_round(r):
    r = str(r).strip().lower()
    if r == "wildcard":
        return 0
    if r == "division":
        return 1
    if r == "confchamp":
        return 2
    if r == "superbowl":
        return 3
    return np.nan    # drop anything else

df['round_code'] = df['deepest_round'].apply(map_round)
df = df.dropna(subset=['round_code'])
df['round_code'] = df['round_code'].astype(int)

y = df['round_code']

# ---- feature set ----
feat_num = ['seed', 'new_injury_count', 'team_strength']
feat_bin = ['bye','double_bye']                      # already excluded 'rested' teams

for col in feat_num + feat_bin:
    if col not in df.columns:
        df[col] = 0                     # create missing columns

X = df[feat_num + feat_bin].copy()

# ───────────── 2) Pre‑processing pipeline ─────────────
preproc = ColumnTransformer(
    [("num", StandardScaler(), feat_num),
     ("bin", "passthrough",    feat_bin)]
)

ord_pipe = Pipeline(
    steps=[("prep", preproc),
           ("ord_logit", LogisticIT())]
)

# ───────────── 3) 5‑fold CV evaluation ─────────────
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
strat_labels = y                       # already ordinal; strat ok

y_pred = cross_val_predict(
    ord_pipe, X, y,
    cv=cv.split(X, strat_labels),
    n_jobs=-1
)

acc  = accuracy_score(y, y_pred)
mae  = mean_absolute_error(y, y_pred)
kw2  = quadratic_weighted_kappa(y, y_pred, n_cat=4)

print("\n📊  5‑fold cross‑validated performance")
print(f"Accuracy                 : {acc:.3f}")
print(f"Mean absolute error      : {mae:.3f}")
print(f"Quadratic weighted κ     : {kw2:.3f}")

# ───────────── 4) Fit final model on full data ─────────────
ord_pipe.fit(X, y)

print("\n✅  Final ordered‑logit model fitted on ALL data.")

# ───────────── 5) Coefficient table ─────────────
mdl: LogisticIT = ord_pipe.named_steps['ord_logit']

coef   = mdl.coef_.ravel()                   # shape (n_features,)
cutpts = mdl.theta_                          # thresholds

feat_order = feat_num + feat_bin
coef_tbl = pd.DataFrame({
    "feature": feat_order,
    "beta":    coef
})
print("\n📄  Feature coefficients (positive ⇒ deeper run):")
print(coef_tbl.to_string(index=False, formatters={"beta":"{:+.4f}".format}))

cut_tbl = pd.Series(cutpts, name="threshold").to_frame()
cut_tbl.index = ["τ₁ (WC→DIV)", "τ₂ (DIV→CC)", "τ₃ (CC→SB)"]
print("\nThreshold parameters:")
print(cut_tbl.to_string(formatters={"threshold":"{:+.4f}".format}))

# ───────────── 6) Permutation importance ─────────────
print("\n🔄  Permutation importance (decrease in κ, 30 repeats)…")
perm = permutation_importance(
    ord_pipe, X, y,
    scoring=lambda est, X_, y_: quadratic_weighted_kappa(
        y_, est.predict(X_), n_cat=4),
    n_repeats=30,
    random_state=42
)
imp = pd.DataFrame({
    "feature": feat_order,
    "mean_kappa_drop": -perm.importances_mean,    # drop = negative change
    "std":  perm.importances_std
}).sort_values(by="mean_kappa_drop", ascending=False)

print(imp.to_string(index=False, formatters={
    "mean_kappa_drop": "{:.4f}".format,
    "std":             "{:.4f}".format
}))

try:
    import matplotlib.pyplot as plt
    plt.figure(figsize=(7, 4))
    plt.bar(imp['feature'], imp['mean_kappa_drop'],
            yerr=imp['std'], capsize=4)
    plt.ylabel("↓ κ when shuffled")
    plt.xticks(rotation=45, ha="right")
    plt.title("Permutation importance – ordered‑logit")
    plt.tight_layout()
    plt.show()
except Exception as e:
    print("Skipping importance plot:", e)

# ───────────── 7) Save model (optional) ─────────────
# from joblib import dump
# dump(ord_pipe, "ordered_logit_deepest_round.joblib")

print("\n🎯  You can now use `ord_pipe.predict_proba(X_new)` to obtain\n"
      "    full probability distributions over playoff‑round outcomes.")
