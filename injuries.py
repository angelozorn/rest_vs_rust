import nfl_data_py as nfl
import pandas as pd

# Define the range of years with available data
years = range(2009, 2024)  # Injury data is available starting from 2009

# Fetch the injury data
injury_data = nfl.import_injuries(years)

# Debug: Print available columns in the injury data
print("Columns in injury_data:", injury_data.columns.tolist())

# Ensure 'full_name' column exists using available column names
if "player_name" in injury_data.columns:
    injury_data["full_name"] = injury_data["player_name"].fillna("").astype(str)
elif "full_name" in injury_data.columns:
    injury_data["full_name"] = injury_data["full_name"].fillna("").astype(str)
else:
    print("Neither 'player_name' nor 'full_name' columns found in the dataset.")
    exit(1)

# Remove records with a blank full_name
injury_data = injury_data[injury_data["full_name"].str.strip() != ""]

# Filter the injury data to only include records where report_status is "Out" or "Doubtful"
valid_status = ["Out", "Doubtful"]
injury_data = injury_data[injury_data["report_status"].isin(valid_status)]

# Split the data into regular season and playoffs
reg_data = injury_data[injury_data["game_type"] == "REG"]

# Define playoff game types and filter playoff data
playoff_game_types = ["WC", "DIV", "CONF", "SB"]
playoff_data = injury_data[injury_data["game_type"].isin(playoff_game_types)]

if playoff_data.empty:
    print("No playoff data available in the dataset.")
else:
    print(f"Found {len(playoff_data)} playoff records.")

# --- Determine the injury report from the last regular season game ---
# For each team and season, determine the last regular season week
max_week = reg_data.groupby(["season", "team"])["week"].max().reset_index().rename(columns={"week": "max_week"})
reg_last = pd.merge(reg_data, max_week, on=["season", "team"])
reg_last = reg_last[reg_last["week"] == reg_last["max_week"]]

# Group by season and team to get the set of injured players (by full_name) in the last regular season game
reg_players = reg_last.groupby(["season", "team"])["full_name"].unique().reset_index()

# --- Determine the injury report for the first playoff game ---
# Define a mapping for playoff round order
round_order = {"WC": 1, "DIV": 2, "CONF": 3, "SB": 4}
playoff_data["round_order"] = playoff_data["game_type"].map(round_order)

# For each team and season, select the first playoff game record (lowest round_order)
playoff_first = playoff_data.sort_values("round_order").groupby(["season", "team"]).first().reset_index()

# To capture all injury entries from that game (which might span multiple records),
# filter playoff_data to only those records that match the first game round per team.
first_rounds = playoff_first[["season", "team", "round_order"]]
playoff_first_all = pd.merge(playoff_data, first_rounds, on=["season", "team", "round_order"])

# Group by season and team to get the set of injured players (by full_name) in the first playoff game
playoff_players = playoff_first_all.groupby(["season", "team"])["full_name"].unique().reset_index()

# --- Compare the two reports to identify new injuries ---
# Merge the regular season and playoff player lists
comparison = pd.merge(reg_players, playoff_players, on=["season", "team"], how="inner", suffixes=("_reg", "_playoff"))

# For each team and season, find players present in the playoff report but absent in the last regular season report
def get_new_players(row):
    reg_set = set(row["full_name_reg"])
    playoff_set = set(row["full_name_playoff"])
    return list(playoff_set - reg_set)

comparison["new_injuries"] = comparison.apply(get_new_players, axis=1)

# Filter to only those teams with at least one new injury and add a count of new injuries
new_injury_reports = comparison[comparison["new_injuries"].apply(lambda x: len(x) > 0)]
new_injury_reports["new_injury_count"] = new_injury_reports["new_injuries"].apply(len)
new_injury_reports = new_injury_reports[["season", "team", "new_injuries", "new_injury_count"]]

# Display the results
if new_injury_reports.empty:
    print("No new injuries found between the last regular season game and the first playoff game.")
else:
    print("New injuries identified (players with 'Out' or 'Doubtful' in the first playoff game but absent in the final regular season game):")
    print(new_injury_reports)

# Optionally, save the new injury report to a CSV file
new_injury_reports.to_csv("new_injury_report.csv", index=False)

LEFT_FILE = "merged_cleaned_playoff_data.csv"   # The big table with team, wins, losses, ties, etc.
RIGHT_FILE = "new_injury_Report.csv" # The table with season, team, new_injuries, new_injury_count

# Read both files
df_left = pd.read_csv(LEFT_FILE)
df_right = pd.read_csv(RIGHT_FILE)

# Merge on [abbreviation, year_y] from the left to [team, season] from the right
# Using a left merge so we keep all rows from df_left even if they have no match in df_right
df_merged = pd.merge(
    df_left,
    df_right,
    how="left",
    left_on=["abbreviation", "year_y"],
    right_on=["team", "season"]
)

# For rows that don't match, fill in new_injury_count with 0, and new_injuries with null
df_merged["new_injury_count"] = df_merged["new_injury_count"].fillna(0).astype(int)
df_merged["new_injuries"] = df_merged["new_injuries"].fillna("null")

# If you want to remove the now-duplicate 'team' and 'season' columns from df_right,
# you can drop them:
df_merged.drop(["team", "season"], axis=1, inplace=True, errors="ignore")

# Save the merged result to a new CSV file
df_merged.to_csv("playoff_data_injuries_added.csv", index=False)

print("Merging complete. The merged file is saved as merged_file.csv")

