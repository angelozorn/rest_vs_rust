import nfl_data_py as nfl
import pandas as pd

# Define the range of years
years = range(2000, 2024)

# Normalize team abbreviations
team_mapping = {
    "STL": "LAR", "SD": "LAC", "OAK": "LV", "HST": "HOU",
    "CLV": "CLE", "BLT": "BAL", "LA": "LAR"
}

# Define divisions and conferences
divisions = {
    "AFC East": ["BUF", "MIA", "NE", "NYJ"],
    "AFC North": ["BAL", "CIN", "CLE", "PIT"],
    "AFC South": ["HOU", "IND", "JAX", "TEN"],
    "AFC West": ["DEN", "KC", "LV", "LAC"],
    "NFC East": ["DAL", "NYG", "PHI", "WAS"],
    "NFC North": ["CHI", "DET", "GB", "MIN"],
    "NFC South": ["ATL", "CAR", "NO", "TB"],
    "NFC West": ["ARI", "LAR", "SF", "SEA"],
}

# Invert divisions to map teams to their divisions
team_divisions = {team: division for division, teams in divisions.items() for team in teams}

# Separate AFC and NFC teams
afc_teams = [team for team in team_divisions if "AFC" in team_divisions[team]]
nfc_teams = [team for team in team_divisions if "NFC" in team_divisions[team]]

# Function to calculate standings for a given cutoff week
def calculate_standings(cutoff_week, games):
    standings = {team: {"wins": 0, "losses": 0, "ties": 0, "div_wins": 0, "conf_wins": 0, "sov": 0} for team in team_divisions.keys()}
    games_up_to_week = games[games["week"] <= cutoff_week]
    
    for _, game in games_up_to_week.iterrows():
        home_team = game["home_team"]
        away_team = game["away_team"]
        home_score = game["home_score"]
        away_score = game["away_score"]

        if home_score > away_score:
            standings[home_team]["wins"] += 1
            standings[away_team]["losses"] += 1
            if away_team in divisions[team_divisions[home_team]]:
                standings[home_team]["div_wins"] += 1
            if team_divisions[home_team].split()[0] == team_divisions[away_team].split()[0]:
                standings[home_team]["conf_wins"] += 1
            standings[home_team]["sov"] += standings[away_team]["wins"]
        elif home_score < away_score:
            standings[away_team]["wins"] += 1
            standings[home_team]["losses"] += 1
            if home_team in divisions[team_divisions[away_team]]:
                standings[away_team]["div_wins"] += 1
            if team_divisions[home_team].split()[0] == team_divisions[away_team].split()[0]:
                standings[away_team]["conf_wins"] += 1
            standings[away_team]["sov"] += standings[home_team]["wins"]
        else:
            standings[home_team]["ties"] += 1
            standings[away_team]["ties"] += 1
    
    standings_df = pd.DataFrame.from_dict(standings, orient="index").reset_index()
    standings_df.rename(columns={"index": "team"}, inplace=True)
    standings_df["win_pct"] = standings_df["wins"] / (standings_df["wins"] + standings_df["losses"] + standings_df["ties"])
    return standings_df

# Function to assign seeds
def assign_seeds(standings, divisions):
    standings["seed"] = None
    division_winners = []
    for division, teams in divisions.items():
        division_standings = standings[standings["team"].isin(teams)].copy()
        division_standings.sort_values(by=["win_pct", "div_wins", "conf_wins", "sov"], ascending=[False, False, False, False], inplace=True)
        if not division_standings.empty:
            division_winners.append(division_standings.iloc[0])
    division_winners = pd.DataFrame(division_winners)
    division_winners.sort_values(by=["win_pct", "div_wins", "conf_wins", "sov"], ascending=[False, False, False, False], inplace=True)
    for i, team in enumerate(division_winners["team"], start=1):
        standings.loc[standings["team"] == team, "seed"] = i
    wild_cards = standings[standings["seed"].isnull()].copy()
    wild_cards.sort_values(by=["win_pct", "div_wins", "conf_wins", "sov"], ascending=[False, False, False, False], inplace=True)
    for i, team in enumerate(wild_cards["team"], start=5):
        standings.loc[standings["team"] == team, "seed"] = i
    return standings

# Process each year
for year in years:
    print(f"Processing year {year}...")
    games = nfl.import_schedules([year])
    games.replace({"home_team": team_mapping, "away_team": team_mapping}, inplace=True)
    regular_season_games = games[games["game_type"] == "REG"]

    # Calculate standings for week 17 and week 18
    standings_after_week_17 = calculate_standings(17, regular_season_games)
    standings_after_week_18 = calculate_standings(18, regular_season_games)

    # Assign seeds for AFC and NFC separately
    afc_standings_week_17 = assign_seeds(standings_after_week_17[standings_after_week_17["team"].isin(afc_teams)], {k: v for k, v in divisions.items() if "AFC" in k})
    nfc_standings_week_17 = assign_seeds(standings_after_week_17[standings_after_week_17["team"].isin(nfc_teams)], {k: v for k, v in divisions.items() if "NFC" in k})

    afc_standings_week_18 = assign_seeds(standings_after_week_18[standings_after_week_18["team"].isin(afc_teams)], {k: v for k, v in divisions.items() if "AFC" in k})
    nfc_standings_week_18 = assign_seeds(standings_after_week_18[standings_after_week_18["team"].isin(nfc_teams)], {k: v for k, v in divisions.items() if "NFC" in k})

    # Add "after_week" column
    afc_standings_week_17["after_week"] = 17
    nfc_standings_week_17["after_week"] = 17
    afc_standings_week_18["after_week"] = 18
    nfc_standings_week_18["after_week"] = 18

    # Combine results for AFC and NFC
    final_afc_standings = pd.concat([afc_standings_week_17, afc_standings_week_18])
    final_nfc_standings = pd.concat([nfc_standings_week_17, nfc_standings_week_18])

    # Save to CSV
    final_afc_standings.to_csv(f"afc_playoff_standings_{year}.csv", index=False)
    final_nfc_standings.to_csv(f"nfc_playoff_standings_{year}.csv", index=False)

    print(f"Finished processing year {year}.")
