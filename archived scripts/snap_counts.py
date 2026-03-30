import nfl_data_py as nfl
import pandas as pd

# ------------------------------------------
# 1. Import Data
# ------------------------------------------
years = range(2012, 2023)
snap_counts = nfl.import_snap_counts(years)
rosters = nfl.import_weekly_rosters(years)

# Quick check: print the columns in snap_counts
print("Columns in snap_counts:", snap_counts.columns.tolist())

# ------------------------------------------
# 2. Merge Roster (to get jersey_number)
# ------------------------------------------
snap_counts = snap_counts.merge(
    rosters[["player_name", "jersey_number", "team", "week", "season"]],
    left_on=["player", "team", "week", "season"],
    right_on=["player_name", "team", "week", "season"],
    how="left"
)

if "jersey_number" not in snap_counts.columns:
    print("Jersey number could not be added to the snap counts data.")
    exit()

snap_counts["jersey_number"] = snap_counts["jersey_number"].fillna(0).astype(int)

# ------------------------------------------
# 3. Filter to Last Team for Each Player/Season
# ------------------------------------------
# Identify the last week in which each player appeared that season
last_team_per_player = (
    snap_counts
    .groupby(["player", "season"], as_index=False)
    .agg(last_week=("week", "max"))
)

# Merge to figure out which team the player was on in that last week
last_team_per_player = last_team_per_player.merge(
    snap_counts[["player", "season", "week", "team"]],
    left_on=["player", "season", "last_week"],
    right_on=["player", "season", "week"],
    how="left"
).drop(columns=["week"])

# Keep only data from that final team
snap_counts = snap_counts.merge(
    last_team_per_player[["player", "season", "team"]],
    on=["player", "season", "team"],
    how="inner"
)

# ------------------------------------------
# 4. Derive Special Teams Snaps, then "Pure Offense" Snaps
# ------------------------------------------
# If snap_ct is the total snaps played, we can get special_teams_snaps:
if "snap_ct" not in snap_counts.columns:
    raise ValueError(
        "Your snap_counts data does not include 'snap_ct'. "
        "Cannot derive special_teams_snaps automatically."
    )

snap_counts["special_teams_snaps"] = (
    snap_counts["snap_ct"]
    - snap_counts["offense_snaps"]
    - snap_counts["defense_snaps"]
)

# Now subtract those special teams snaps from offense_snaps
snap_counts["pure_offense_snaps"] = (
    snap_counts["offense_snaps"] - snap_counts["special_teams_snaps"]
)

# Clip at 0 in case of data anomalies
snap_counts["pure_offense_snaps"] = snap_counts["pure_offense_snaps"].clip(lower=0)

# ------------------------------------------
# 5. Calculate Team-Level Off/Def Snaps per Game
# ------------------------------------------
team_snaps = (
    snap_counts
    .groupby(["season", "week", "team"], as_index=False)
    .agg(
        total_offense_snaps=("pure_offense_snaps", "sum"),
        total_defense_snaps=("defense_snaps", "sum")
    )
)

# Merge back into snap_counts so each row knows the total snaps for that game
snap_counts = snap_counts.merge(team_snaps, on=["season", "week", "team"], how="left")

# ------------------------------------------
# 6. Compute Snap Share for Each Player-Game
# ------------------------------------------
snap_counts["off_snap_share"] = (
    snap_counts["pure_offense_snaps"] / snap_counts["total_offense_snaps"]
)
snap_counts["def_snap_share"] = (
    snap_counts["defense_snaps"] / snap_counts["total_defense_snaps"]
)

# ------------------------------------------
# 7. Only consider games where the player had > 0 snaps for that phase
#    and then average those shares across those "active" games.
# ------------------------------------------
off_df = snap_counts[snap_counts["pure_offense_snaps"] > 0].copy()
def_df = snap_counts[snap_counts["defense_snaps"] > 0].copy()

off_agg = (
    off_df
    .groupby(["player", "pfr_player_id", "jersey_number", "team", "season"], as_index=False)
    .agg(
        avg_off_snap_share=("off_snap_share", "mean"),
        off_games_played=("week", "count")
    )
)

def_agg = (
    def_df
    .groupby(["player", "pfr_player_id", "jersey_number", "team", "season"], as_index=False)
    .agg(
        avg_def_snap_share=("def_snap_share", "mean"),
        def_games_played=("week", "count")
    )
)

# Merge the offense and defense aggregates
final_data = pd.merge(
    off_agg, def_agg,
    on=["player", "pfr_player_id", "jersey_number", "team", "season"],
    how="outer"
)

# If a player never played offense or defense, fill missing columns with 0
final_data["avg_off_snap_share"] = final_data["avg_off_snap_share"].fillna(0)
final_data["avg_def_snap_share"] = final_data["avg_def_snap_share"].fillna(0)
final_data["off_games_played"] = final_data["off_games_played"].fillna(0).astype(int)
final_data["def_games_played"] = final_data["def_games_played"].fillna(0).astype(int)

# ------------------------------------------
# 8. Save / Inspect Results
# ------------------------------------------
output_file = "snap_share_excluding_special_teams_2012_2022.csv"
final_data.to_csv(output_file, index=False)
print(f"Saved results to {output_file}")
print(final_data.head(10))
