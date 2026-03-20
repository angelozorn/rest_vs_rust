from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.ensemble import GradientBoostingClassifier
import pandas as pd

df = pd.read_csv("playoff_data_injuries_added.csv")

def get_overall_seed(row):
    conf = str(row['conference']).strip().upper()
    if conf == 'AFC':
        return row['afc_seed']
    elif conf == 'NFC':
        return row['nfc_seed']
    else:
        return None

df['seed'] = df.apply(get_overall_seed, axis=1)
df['seed'] = pd.to_numeric(df['seed'], errors='coerce')
df['team_strength'] = df['net pts']

# 1) Build the subset for year>=2009, seeding_impact='N'
df_ml = df[(df['year_x'] >= 2009) & (df['seeding_impact'] == 'N')].copy()

# 2) Define y and X
# Suppose we classify "Reached ConfChamp or beyond" vs. not:
df_ml['target'] = df_ml['deepest_round'].apply(lambda dr: 1 if str(dr).strip().lower() in ['confchamp','superbowl'] else 0)

features = ['rested','seed','bye','new_injury_count','team_strength','double_bye']
feature_cols = ['rested', 'seed', 'bye', 'new_injury_count', 'team_strength','double_bye']  # Example
X = df_ml[features].fillna(0)
y = df_ml['target']

# 3) Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4) Fit Random Forest
# base estimator
model_gb = GradientBoostingClassifier(random_state=42)
# reasonably sized grid; expand / contract as compute permits
param_grid_rf = {
    "n_estimators": [200, 500, 800],
    "max_depth": [None, 4, 6, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2", None]
}

param_grid_gb = {
    "n_estimators": [200, 400, 600],
    "learning_rate": [0.03, 0.1, 0.2],
    "max_depth": [2, 3, 4],
    "subsample": [0.8, 1.0]
}

cv_splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid_gb = GridSearchCV(model_gb, param_grid_gb, cv=cv_splitter,
                       scoring="roc_auc", n_jobs=-1, verbose=1)

print("\n🔧  Running 5‑fold GridSearchCV …")
grid_gb.fit(X, y)

print("\n✅  Best parameters found:")
for k, v in grid_gb.best_params_.items():
    print(f"   {k:18s}: {v}")

print(f"\n🏆  Best 5‑fold ROC‑AUC : {grid_gb.best_score_:.3f}")

best_rf = grid_gb.best_estimator_

# ──────────────────────────────────────────────────────────────────────────────
# 2) Cross‑validated accuracy & confusion matrix on held‑out fold predictions
# ──────────────────────────────────────────────────────────────────────────────
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    RocCurveDisplay
)

y_pred_cv   = cross_val_predict(best_rf, X, y, cv=cv_splitter)
y_proba_cv  = cross_val_predict(best_rf, X, y, cv=cv_splitter,
                                method="predict_proba")[:, 1]

print("\n📊  Classification report (pooled CV predictions):")
print(classification_report(y, y_pred_cv, digits=3))

cm = confusion_matrix(y, y_pred_cv)
print("Confusion‑matrix (rows=true, cols=predicted):\n", cm)

# Optional: ROC curve
try:
    import matplotlib.pyplot as plt
    RocCurveDisplay.from_predictions(y, y_proba_cv)
    plt.title("Cross‑validated ROC curve – best RF model")
    plt.show()
except Exception as e:
    print("Skipping ROC plot:", e)

# ──────────────────────────────────────────────────────────────────────────────
# 3) Permutation Importance (global, model‑agnostic)
# ──────────────────────────────────────────────────────────────────────────────
from sklearn.inspection import permutation_importance

print("\n🔄  Computing permutation importance (50 repeats)…")
perm = permutation_importance(
    best_rf,
    X, y,
    n_repeats=50,
    random_state=42,
    scoring="roc_auc"
)

# Create a nicely sorted table
importances = pd.DataFrame({
    "feature": feature_cols,
    "importance_mean": perm.importances_mean,
    "importance_std": perm.importances_std
}).sort_values(by="importance_mean", ascending=False)

print("\n🌟  Permutation Importance (decrease in ROC‑AUC when shuffled):")
print(importances.to_string(index=False, formatters={
    "importance_mean": "{:.4f}".format,
    "importance_std":  "{:.4f}".format
}))

# Optional bar plot
try:
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 4))
    plt.bar(importances["feature"], importances["importance_mean"],
            yerr=importances["importance_std"], capsize=4)
    plt.title("Permutation Importance – best RF model")
    plt.ylabel("Mean Δ ROC‑AUC (5‑fold CV)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.show()
except Exception as e:
    print("Skipping importance plot:", e)