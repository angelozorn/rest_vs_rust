"""
ordinal_deepest_round.py  —  Ordered‑logit for deepest playoff round (2002‑present)

Target (ordinal):
    0 Wildcard · 1 Division · 2 ConfChamp · 3 SuperBowl

Features:
    seed · team_strength · bye · strk_num
"""

# ── Imports ───────────────────────────────────────────────────────────────
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from mord import LogisticAT          # pip install mord

# ── 1) Load data ──────────────────────────────────────────────────────────
root_dir  = Path(__file__).resolve().parents[1]      # …/project
csv_path  = root_dir / "playoff_data_injuries_added.csv"

df = pd.read_csv(csv_path)
df = df[df["year_x"] >= 2002].copy()

# ── 2) Feature engineering ───────────────────────────────────────────────
def parse_strk(s: str) -> int:
    """'2W' → +2, '3L' → -3, else 0."""
    try:
        s = str(s).strip().upper()
        return int(s[:-1]) * (1 if s[-1] == "W" else -1)
    except Exception:
        return 0

df["strk_num"] = df["strk"].apply(parse_strk)

# seed: coerce → numeric, NaN stays for imputer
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

# bye: make sure 0/1 numeric, leave NaN for imputer in case of blanks
df["bye"] = pd.to_numeric(df.get("bye"), errors="coerce")

# team strength proxy
strength_col = None
for cand in ["net pts", "team_strength", "srs", "elo"]:
    if cand in df.columns:
        strength_col = cand
        break
if strength_col is None:
    raise ValueError("No column found for team strength (tried net pts / team_strength / srs / elo)")

df["team_strength"] = pd.to_numeric(df[strength_col], errors="coerce")

# ── 3) Encode target ──────────────────────────────────────────────────────
round_map = {
    "wildcard": 0,
    "division": 1,
    "confchamp": 2,
    "superbowl": 3,
}
df["deepest_round_clean"] = (
    df["deepest_round"].str.strip().str.lower().map(round_map)
)

df = df.dropna(subset=["deepest_round_clean"])  # must know the round
df["deepest_round_clean"] = df["deepest_round_clean"].astype(int)

FEATURES = ["seed", "team_strength", "bye", "strk_num"]
TARGET = "deepest_round_clean"

X = df[FEATURES]
y = df[TARGET]

# ── 4) Pre‑processing + model pipeline ────────────────────────────────────
num_prep = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale",  StandardScaler())
])

pre = ColumnTransformer(
        [("num", num_prep, FEATURES)],
        remainder="drop"
)

pipe = Pipeline([
    ("prep",  pre),
    ("model", LogisticAT(alpha=0.0, max_iter=1000))
])

# ── 5) 5‑fold cross‑validation ────────────────────────────────────────────
cv = KFold(n_splits=5, shuffle=True, random_state=42)
acc = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy", error_score="raise")
print("──── Ordered‑Logit 5‑fold CV ────")
print(f"Accuracy: {acc.mean():.3f}  ±{acc.std():.3f}")

# ── 6) Train / test split diagnostics ─────────────────────────────────────
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

pipe.fit(X_tr, y_tr)



y_pred = pipe.predict(X_te)

print("\n──── Test‑set metrics ────")
print(f"Accuracy: {accuracy_score(y_te, y_pred):.3f}")
print("\nClassification report:")
print(classification_report(
    y_te, y_pred,
    target_names=["Wildcard", "Division", "ConfChamp", "SuperBowl"]
))
print("\nConfusion matrix (rows = true, cols = pred):")
print(confusion_matrix(y_te, y_pred))

# ── 7) Feature coefficients (standardised) ────────────────────────────────
coef = pipe.named_steps["model"].coef_.flatten()
coef_series = pd.Series(coef, index=FEATURES).sort_values(ascending=False)

print("\n🔎 Standardised log‑odds coefficients (+ deeper run):")
print(coef_series.apply("{:+.4f}".format).to_string())

# ── 8) (optional) save model ──────────────────────────────────────────────
# from joblib import dump
# dump(pipe, root_dir / "ordinal_deepest_round_2002plus.joblib")
