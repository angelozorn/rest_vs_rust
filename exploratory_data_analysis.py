import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt1
import seaborn as sns
import numpy as np

# =============================================================================
# Section 1: Stacked Bar Chart for Championship Wins by Bye Status
# =============================================================================
# (Compare: Super Bowl wins, AFC championships, and NFC championships for teams with a bye vs. without a bye)
# First, load the raw data to compute these counts.
df = pd.read_csv("playoff_data_injuries_added.csv")

# Compute Super Bowl win counts
sb_with_bye = df[(df['superbowl'] == 1) & (df['bye'] == 1)].shape[0]
sb_without_bye = df[(df['superbowl'] == 1) & (df['bye'] == 0)].shape[0]

# Compute AFC Championship win counts (teams in AFC reaching either "confchamp" or "superbowl")
afc_with_bye = df[
    (df['conference'].str.upper() == 'AFC') &
    (df['deepest_round'].str.strip().str.lower().isin(['confchamp', 'superbowl'])) &
    (df['bye'] == 1)
].shape[0]
afc_without_bye = df[
    (df['conference'].str.upper() == 'AFC') &
    (df['deepest_round'].str.strip().str.lower().isin(['confchamp', 'superbowl'])) &
    (df['bye'] == 0)
].shape[0]

# Compute NFC Championship win counts (teams in NFC reaching either "confchamp" or "superbowl")
nfc_with_bye = df[
    (df['conference'].str.upper() == 'NFC') &
    (df['deepest_round'].str.strip().str.lower().isin(['confchamp', 'superbowl'])) &
    (df['bye'] == 1)
].shape[0]
nfc_without_bye = df[
    (df['conference'].str.upper() == 'NFC') &
    (df['deepest_round'].str.strip().str.lower().isin(['confchamp', 'superbowl'])) &
    (df['bye'] == 0)
].shape[0]

categories = ['Super Bowl', 'AFC Championship', 'NFC Championship']
with_bye_counts = [sb_with_bye, afc_with_bye, nfc_with_bye]
without_bye_counts = [sb_without_bye, afc_without_bye, nfc_without_bye]

df_counts = pd.DataFrame({'With Bye': with_bye_counts, 'Without Bye': without_bye_counts}, index=categories)

plt.figure(figsize=(10, 6))
df_counts.plot(kind='bar', stacked=True)
plt.ylabel('Count')
plt.title('Championship Wins by Bye Status')
#plt.show()

# =============================================================================
# Section 2: Load Data and Create Columns
# =============================================================================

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
seed_range = list(range(1, 8))  # Ensure seeds 1 through 7

# =============================================================================
# Section 3: Championship Breakdown
# =============================================================================
# 3.1 Super Bowl Winners Breakdown
df_sb_winners = df[df['superbowl'] == 1]
sb_seed_counts = df_sb_winners['seed'].value_counts().sort_index()
sb_seed_counts = sb_seed_counts.reindex(seed_range, fill_value=0)
print("Super Bowl Winner Seed Counts:")
print(sb_seed_counts)

plt.figure(figsize=(10, 6))
sns.barplot(x=sb_seed_counts.index, y=sb_seed_counts.values, palette="viridis")
plt.xlabel("Seed")
plt.ylabel("Number of Super Bowl Wins")
plt.title("Number of Times Each Seed Won the Super Bowl")
#plt.show()

# 3.2 AFC Championship Winners Breakdown
df_afc_champ = df[
    (df['conference'].str.upper() == 'AFC') &
    (df['deepest_round'].str.strip().str.lower().isin(['confchamp', 'superbowl']))
]
afc_seed_counts = df_afc_champ['afc_seed'].value_counts().sort_index()
afc_seed_counts = afc_seed_counts.reindex(seed_range, fill_value=0)
print("AFC Championship Winner Seed Counts:")
print(afc_seed_counts)

plt.figure(figsize=(10, 6))
sns.barplot(x=afc_seed_counts.index, y=afc_seed_counts.values, palette="Blues")
plt.xlabel("AFC Seed")
plt.ylabel("Number of AFC Championships")
plt.title("Number of Times Each AFC Seed Won the AFC Championship")
#plt.show()

# 3.3 NFC Championship Winners Breakdown
df_nfc_champ = df[
    (df['conference'].str.upper() == 'NFC') &
    (df['deepest_round'].str.strip().str.lower().isin(['confchamp', 'superbowl']))
]
nfc_seed_counts = df_nfc_champ['nfc_seed'].value_counts().sort_index()
nfc_seed_counts = nfc_seed_counts.reindex(seed_range, fill_value=0)
print("NFC Championship Winner Seed Counts:")
print(nfc_seed_counts)

plt.figure(figsize=(10, 6))
sns.barplot(x=nfc_seed_counts.index, y=nfc_seed_counts.values, palette="Reds")
plt.xlabel("NFC Seed")
plt.ylabel("Number of NFC Championships")
plt.title("Number of Times Each NFC Seed Won the NFC Championship")
#plt.show()

# =============================================================================
# Section 4: Analysis of First Round Wins for Teams Without a Bye
# =============================================================================
df_no_bye = df[df['bye'] == 0]
grouped = df_no_bye.groupby('seed').agg(
    first_round_games=('team', 'count'),
    first_round_wins=('playoff_wins', lambda x: (x >= 1).sum())
).reset_index()
grouped = grouped.set_index('seed').reindex(seed_range, fill_value=0).reset_index()
grouped['first_round_win_pct'] = grouped['first_round_wins'] / grouped['first_round_games']
print("First Round Results (Teams Without a Bye) by Seed:")
print(grouped)

plt.figure(figsize=(10, 6))
ax = sns.pointplot(x='seed', y='first_round_win_pct', data=grouped, color='blue', markers='o', linestyles='--')
plt.xlabel("Seed")
plt.ylabel("First Round Win Percentage")
plt.title("First Round Win Percentage by Seed (Teams Without a Bye)")
plt.ylim(0, 1)
for index, row in grouped.iterrows():
    ax.text(index, row['first_round_win_pct'] + 0.03, f"{row['first_round_win_pct']:.2%}",
            horizontalalignment='center', size='medium', color='black')
#plt.show()

# =============================================================================
# Section 5: Analysis of Second Round Win Percentage
# =============================================================================
teams_bye = df[df['bye'] == 1]
total_bye = teams_bye.shape[0]
bye_second_round_wins = teams_bye[teams_bye['playoff_wins'] >= 1].shape[0]
bye_second_round_win_pct = bye_second_round_wins / total_bye

teams_no_bye = df[df['bye'] == 0]
no_bye_denominator = teams_no_bye[teams_no_bye['playoff_wins'] >= 1].shape[0]
no_bye_second_round_wins = teams_no_bye[teams_no_bye['playoff_wins'] >= 2].shape[0]
no_bye_second_round_win_pct = no_bye_second_round_wins / no_bye_denominator if no_bye_denominator > 0 else 0

print("Second Round Win Percentage:")
print("Teams with Bye: {:.2%} ({} out of {})".format(bye_second_round_win_pct, bye_second_round_wins, total_bye))
print("Teams without Bye (conditional on winning Round 1): {:.2%} ({} out of {})".format(no_bye_second_round_win_pct, no_bye_second_round_wins, no_bye_denominator))

second_round_data = pd.DataFrame({
    'Group': ['With Bye', 'Without Bye'],
    'Second Round Win %': [bye_second_round_win_pct, no_bye_second_round_win_pct]
})
plt.figure(figsize=(8, 6))
sns.barplot(x='Group', y='Second Round Win %', data=second_round_data, palette="Set2")
plt.ylim(0, 1)
plt.title("Second Round Win Percentage")
plt.ylabel("Win Percentage")
#plt.show()

# =============================================================================
# Section 6: Breakdown of Deepest Round by Seed
# =============================================================================
deepest_round_breakdown = pd.pivot_table(
    df,
    index='seed',
    columns='deepest_round',
    values='team',
    aggfunc='count',
    fill_value=0
)
deepest_round_breakdown = deepest_round_breakdown.reindex(seed_range, fill_value=0)
print("Breakdown of Deepest Round by Seed:")
print(deepest_round_breakdown)

plt.figure(figsize=(12, 8))
sns.heatmap(deepest_round_breakdown, annot=True, fmt="d", cmap="YlGnBu")
plt.title("Breakdown of Deepest Round by Seed")
plt.xlabel("Deepest Round")
plt.ylabel("Seed")
#plt.show()

# =============================================================================
# Section 7: Aggregated Analysis of Bye Teams' Performance Details
# =============================================================================
bye_teams = df[df['bye'] == 1].copy()

def parse_last5(x):
    try:
        parts = x.split("-")
        wins = int(parts[0].strip())
        losses = int(parts[1].strip())
        ties = int(parts[2].strip()) if len(parts) > 2 else 0
        return wins, losses, ties
    except:
        return np.nan, np.nan, np.nan

bye_teams[['last5_wins', 'last5_losses', 'last5_ties']] = bye_teams["last 5"].apply(lambda x: pd.Series(parse_last5(x)))

def parse_strk(x):
    try:
        x = str(x).strip()
        num = int(x[:-1])
        typ = x[-1].upper()
        return num, typ
    except:
        return np.nan, None

bye_teams[['streak_number', 'streak_type']] = bye_teams["strk"].apply(lambda x: pd.Series(parse_strk(x)))

def parse_score(x):
    try:
        parts = x.split("-")
        team_score = int(parts[0].strip())
        opp_score = int(parts[1].strip())
        return team_score - opp_score
    except:
        return np.nan

bye_teams["first_playoff_margin"] = bye_teams["first_playoff_score"].apply(parse_score)

avg_last5_wins = bye_teams["last5_wins"].mean()
avg_last5_losses = bye_teams["last5_losses"].mean()
avg_last5_ties = bye_teams["last5_ties"].mean()
avg_streak = bye_teams["streak_number"].mean()
pct_win_streak = (bye_teams["streak_type"] == "W").mean() * 100
avg_first_playoff_margin = bye_teams["first_playoff_margin"].mean()
std_first_playoff_margin = bye_teams["first_playoff_margin"].std()

print("\nAggregated Performance Metrics for Bye Teams:")
print("Last 5 Games: Average Wins: {:.2f}, Losses: {:.2f}, Ties: {:.2f}".format(avg_last5_wins, avg_last5_losses, avg_last5_ties))
print("Current Streak: Average streak length: {:.2f}, {:.1f}% are win streaks".format(avg_streak, pct_win_streak))
print("First Playoff Game Margin: Average margin: {:.2f} points, Std Dev: {:.2f}".format(avg_first_playoff_margin, std_first_playoff_margin))

plt.figure(figsize=(10, 6))
sns.histplot(bye_teams["first_playoff_margin"].dropna(), bins=10, kde=True, color='teal')
plt.title("Distribution of First Playoff Game Margins for Bye Teams")
plt.xlabel("Margin (Points)")
plt.ylabel("Frequency")
#plt.show()

# =============================================================================
# Section 8: Quadrant Plot - Streak vs. First Playoff Game Margin for Bye Teams
# =============================================================================
def convert_streak(num, typ):
    if pd.isnull(num) or typ is None:
        return np.nan
    return num if typ == "W" else -num

bye_teams["streak_value"] = bye_teams.apply(lambda row: convert_streak(row["streak_number"], row["streak_type"]), axis=1)

plt.figure(figsize=(10, 8))
plt.axhline(0, color="grey", linestyle="--")
plt.axvline(0, color="grey", linestyle="--")
plt.scatter(bye_teams["streak_value"], bye_teams["first_playoff_margin"],
            c="purple", s=100, alpha=0.7, edgecolors="k")
plt.xlabel("Streak Value (Positive = Win, Negative = Loss)")
plt.ylabel("First Playoff Game Margin (Points)")
plt.title("Quadrant Plot: Streak vs. First Playoff Game Margin for Bye Teams")
plt.grid(True)
#plt.show()

# =============================================================================
# Section 9: Histogram & Quadrant Plot - For Non-Bye Teams (First Round)
# =============================================================================
non_bye_teams = df[df['bye'] == 0].copy()
non_bye_teams["first_playoff_margin"] = non_bye_teams["first_playoff_score"].apply(parse_score)


non_bye_teams[['streak_number', 'streak_type']] = non_bye_teams["strk"].apply(lambda x: pd.Series(parse_strk(x)))
non_bye_teams["streak_value"] = non_bye_teams.apply(lambda row: convert_streak(row["streak_number"], row["streak_type"]), axis=1)

plt.figure(figsize=(10, 8))
plt.axhline(0, color="grey", linestyle="--")
plt.axvline(0, color="grey", linestyle="--")
plt.scatter(non_bye_teams["streak_value"], non_bye_teams["first_playoff_margin"],
            c="orange", s=100, alpha=0.7, edgecolors="k")
plt.xlabel("Streak Value (Positive = Win, Negative = Loss)")
plt.ylabel("First Round Game Margin (Points)")
plt.title("Quadrant Plot: Streak vs. First Round Game Margin for Non-Bye Teams")
plt.grid(True)
#plt.show()

# =============================================================================
# Section 10: Grouping Teams into DataFrames and Displaying Heads
# =============================================================================
fields = ['seeding_impact', 'playoff_wins', 'playoff_losses', 'playoff_games',
          'deepest_round', 'first_playoff_round', 'first_playoff_score', 'bye?',
          'strk', 'rested_3+', 'rested_qb', 'double_bye', 'bye', 'rested', 'superbowl',
          'abbreviation', 'year_y']

df_seeding_impact_N = df[df['seeding_impact'] == 'N'][fields]
print("Head of DataFrame: Teams with seeding_impact = 'N'")
print(df_seeding_impact_N.head())

df_bye = df[df['bye'] == 1][fields]
print("Head of DataFrame: Teams that had a bye")
print(df_bye.head())


# =============================================================================
# Section 11: Distribution of new_injury_count by seeding_impact (2009+)
# =============================================================================

df_injury = df[df['year_x'] >= 2009].copy()

# Make sure we handle missing values for new_injury_count
df_injury['new_injury_count'] = df_injury.get('new_injury_count', 0).fillna(0)

# Build a crosstab: rows are new_injury_count, columns are seeding_impact (Y or N).
counts = pd.crosstab(df_injury['new_injury_count'], df_injury['seeding_impact'])

print("\n=== Number of Occurrences of new_injury_count by Seeding Impact (2009+) ===")
print(counts)

# Plot a bar chart comparing the distribution of new_injury_count for Y vs N
plt.figure(figsize=(10, 6))
counts.plot(kind='bar', alpha=0.7, ax=plt.gca())  # use plt.gca() so we can set labels easily
plt.xlabel("new_injury_count")
plt.ylabel("Number of Occurrences")
plt.title("Distribution of new_injury_count by Seeding Impact (2009+)")
plt.legend(title="Seeding Impact", labels=["N", "Y"])  # re-label columns as needed
# plt.show()  # you can un-comment this if desired

# Build df_injury_sub, removing seeding_impact = 'Y', new_injury_count = 0,
# AND now removing any teams that have rested == 1
df_injury_sub = df_injury[
    (df_injury['seeding_impact'] == 'N') &
    (df_injury['new_injury_count'] > 0) &
    (df_injury['rested'] == 0)
].copy()

print(f"\nNumber of teams (2009+) with seeding_impact='N', new_injury_count>0, rested=0: {len(df_injury_sub)}")

# Create a human-readable label for bye (0=No Bye, 1=Bye)
df_injury_sub['bye_label'] = df_injury_sub['bye'].apply(lambda x: "Bye" if x == 1 else "No Bye")

# Build a crosstab: rows are seed (1–7), columns are Bye vs No Bye
df_injury_sub['seed'] = pd.to_numeric(df_injury_sub['seed'], errors='coerce').fillna(0)
counts = pd.crosstab(df_injury_sub['seed'], df_injury_sub['bye_label'])
counts = counts.reindex(range(1,8), fill_value=0)

print("\n=== Distribution of Seed vs. Bye for seeding_impact='N', new_injury_count>0, rested=0 (2009+) ===")
print(counts)

# Plot a stacked bar chart of seed vs. bye status
plt.figure(figsize=(10, 6))
counts.plot(kind='bar', stacked=True, ax=plt.gca(), alpha=0.8, width=0.8)
plt.title("Seed vs. Bye (seeding_impact='N', new_injury_count>0, rested=0, 2009+)")
plt.xlabel("Seed")
plt.ylabel("Number of Teams")
plt.legend(title="Bye Status")
# plt.show()

# =============================================================================
# Section 11.2: Distinguish Super Bowl Win vs. Super Bowl Loss
# (teams with seeding_impact='N', new_injury_count>0, rested=0, 2009+)
# =============================================================================

def classify_outcome(row):
    dr = str(row['deepest_round']).strip().lower()
    sb = row['superbowl']
    if dr == 'superbowl':
        if sb == 1:
            return "SuperBowl (Win)"
        else:
            return "SuperBowl (Loss)"
    elif dr in ['wildcard', 'division', 'confchamp']:
        return dr.capitalize()  # e.g. "Wildcard", "Division", "Confchamp"
    else:
        return "Other"

df_injury_sub['final_outcome'] = df_injury_sub.apply(classify_outcome, axis=1)

outcome_ct = pd.crosstab(df_injury_sub['seed'], df_injury_sub['final_outcome'])
outcome_ct = outcome_ct.reindex(range(1, 8), fill_value=0)

print("\n=== Distribution of Final Outcome by Seed (seeding_impact='N', new_injury_count>0, rested=0, 2009+) ===")
print(outcome_ct)

plt1.figure(figsize=(10, 6))
col_order = outcome_ct.columns.tolist()
print("\nColumns in final_outcome (for debugging):", col_order)

colors_dict = {
    'Wildcard': '#6baed6',
    'Division': '#74c476',
    'Confchamp': '#fd8d3c',
    'SuperBowl (Loss)': '#ff9896',
    'SuperBowl (Win)': '#fdae6b',
    'Other': '#999999'
}
color_list = [colors_dict.get(cat, '#999999') for cat in col_order]

outcome_ct[col_order].plot(kind='bar', stacked=True, color=color_list, ax=plt.gca(), width=0.8)
plt1.title("Seed vs. Final Outcome (Super Bowl Win vs. Loss)\n(seeding_impact='N', new_injury_count>0, rested=0, 2009+)")
plt1.xlabel("Seed")
plt1.ylabel("Number of Teams")
plt1.legend(title="Final Outcome")
plt1.show()

sb_winners = df_injury_sub[
    (df_injury_sub['deepest_round'].str.strip().str.lower() == 'superbowl') &
    (df_injury_sub['superbowl'] == 1)
]
count_winners = sb_winners.shape[0]
print(f"\n=== Checking Super Bowl Winners in Subset (N + new_injury_count>0 + rested=0, 2009+) ===")
print(f"Total teams in subset: {df_injury_sub.shape[0]}")
if count_winners > 0:
    print(f"{count_winners} team(s) in this subset actually won the Super Bowl.")
    print(sb_winners[['team', 'year_x', 'new_injury_count', 'deepest_round', 'superbowl']])
else:
    print("No teams in this subset actually won the Super Bowl.")

# =============================================================================
# Section 13: Distribution of new_injury_count by seeding_impact (2009+)
# =============================================================================

avg_wins_by_seed = df.groupby('seed')['playoff_wins'].mean(numeric_only=True)

# Some seeds might be missing or seed might be NaN. 
# Typically seeds 1–7 matter; if you have seed=0 or missing, we can skip or fill them:
avg_wins_by_seed = avg_wins_by_seed.reindex(range(1, 8), fill_value=0)
print("\nAverage playoff_wins by seed (all years):")
print(avg_wins_by_seed)

df['playoff_outperformance'] = df.apply(
    lambda row: row['playoff_wins'] - avg_wins_by_seed.get(row['seed'], 0),
    axis=1
)

# 3) Now filter to year≥2009, seeding_impact='N', 
#    and compare rested=0 vs. rested=1 on outperformance.
df_sub = df[
    (df['year_x'] >= 2009) &
    (df['seeding_impact'] == 'N')
].copy()

# Then group by rested and compute mean or median of playoff_outperformance
comparison = df_sub.groupby('rested')['playoff_outperformance'].agg(['mean','median','count'])
print("\n=== Seed-Adjusted Outperformance among seeding_impact='N' (2009+) ===")
print(comparison)


plt.figure(figsize=(6, 4))
sns.boxplot(x='rested', y='playoff_outperformance', data=df_sub)
plt.title("Seed-Adjusted Playoff Outperformance (seeding_impact='N', 2009+)")
plt.xlabel("Rested? (0=No, 1=Yes)")
plt.ylabel("Playoff Outperformance vs. Average Seed")
plt.show()