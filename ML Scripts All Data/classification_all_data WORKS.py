"""
logistic_playoff_win.py
───────────────────────
Binary‑logistic model: predicts whether a team wins at least one playoff game.
Applies to ALL seasons back to 2002 and uses only:
    seed, team_strength, bye, streak (signed)
"""

# ── Imports ────────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, roc_auc_score, precision_recall_fscore_support,
                             classification_report, RocCurveDisplay)

# ── 1) Load data ───────────────────────────────────────────────────────────
root_dir  = Path(__file__).resolve().parents[1]      # …/project
csv_path  = root_dir / "playoff_data_injuries_added.csv"

df = pd.read_csv(csv_path)

# keep 2002+
df = df[df['year_x'] >= 2002].copy()

# ── 2) Target variable: won ≥1 playoff game? ───────────────────────────────
# column 'playoff_wins' already exists in supplied dataset
df['won_playoff_game'] = (df['playoff_wins'] >= 1).astype(int)
y = df['won_playoff_game']

# ── 3) Engineering new feature set ─────────────────────────────────────────
def parse_strk(s):
    """
    "3W" -> +3
    "2L" -> -2
    NaN/empty/other -> 0
    """
    try:
        s = str(s).strip().upper()
        if not s or len(s) < 2:
            return 0
        num = int(s[:-1])
        return  num if s[-1] == 'W' else -num
    except Exception:
        return 0

df['strk_num'] = df['strk'].apply(parse_strk)

# ensure seed numeric, fill NaN w/ 0 (will be standardized later)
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

# ensure bye present (0/1)
if 'bye' not in df.columns:
    df['bye'] = 0
df['bye'] = df['bye'].fillna(0).astype(int)

# ensure team_strength present
strength_col = None
for cand in ["net pts", "team_strength", "srs", "elo"]:
    if cand in df.columns:
        strength_col = cand
        break
if strength_col is None:
    raise ValueError("No column found for team strength (tried net pts / team_strength / srs / elo)")

df["team_strength"] = pd.to_numeric(df[strength_col], errors="coerce")

FEATURES = ['seed', 'team_strength', 'bye', 'strk_num']
X = df[FEATURES]

# ── 4) Pre‑processing & model pipeline ─────────────────────────────────────
pre = ColumnTransformer(
        [('num', StandardScaler(), FEATURES)], remainder='drop')

pipe = Pipeline([
    ('prep', pre),
    ('clf', LogisticRegression(max_iter=500, solver='lbfgs', class_weight='balanced'))
])

# ── 5) 5‑fold cross‑validation on full data ────────────────────────────────
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
acc  = cross_val_score(pipe, X, y, cv=cv, scoring='accuracy').mean()
roc  = cross_val_score(pipe, X, y, cv=cv, scoring='roc_auc').mean()

print(f"\n📊  5‑fold CV accuracy : {acc:.3f}")
print(f"📈  5‑fold CV ROC‑AUC : {roc:.3f}")

# ── 6) Train/test split (20 % test) for detailed metrics ───────────────────
X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42)

pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)
y_prob = pipe.predict_proba(X_test)[:, 1]

print("\n───────── Test‑set metrics ─────────")
print(classification_report(y_test, y_pred, digits=3))
print(f"Test ROC‑AUC: {roc_auc_score(y_test, y_prob):.3f}")

try:
    import matplotlib.pyplot as plt
    RocCurveDisplay.from_predictions(y_test, y_prob)
    plt.title("ROC curve – playoff win (≥1) classifier")
    plt.show()
except Exception as e:
    print("Skipping ROC curve:", e)

# ── 7) Examine coefficients (after scaling) ────────────────────────────────
clf = pipe.named_steps['clf']
coef = pd.Series(clf.coef_[0], index=FEATURES)
print("\n🔎  Standardized feature coefficients (positive ⇒ more likely to win ≥1):")
print(
    coef.sort_values(ascending=False)          # order first …
        .apply("{:+.4f}".format)               # … then format each value
        .to_string()
)

# ── 8) Save model (optional) ───────────────────────────────────────────────
# from joblib import dump
# dump(pipe, "logit_playoff_win_2002plus.joblib")
