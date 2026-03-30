import nfl_data_py as nfl
import pandas as pd

# Define the range of years
years = range(2000, 2024)

# Normalize team abbreviations
team_mapping = {
    "STL": "LAR", "SD": "LAC", "OAK": "LV", "HST": "HOU",
    "CLV": "CLE", "BLT": "BAL", "LA": "LAR"
}

# Function to simulate standings with outcomes
def simulate_standings_with_outcome(standings, games, outcomes):
    simulated_standings = standings.copy()
    for game, result in outcomes.items():
        home_team = games.loc[game, "home_team"]
        away_team = games.loc[game, "away_team"]

        # Skip teams not in standings
        if home_team not in simulated_standings.index or away_team not in simulated_standings.index:
            continue

        if result == "home_win":
            simulated_standings.loc[home_team, "wins"] += 1
            simulated_standings.loc[away_team, "losses"] += 1
        elif result == "away_win":
            simulated_standings.loc[away_team, "wins"] += 1
            simulated_standings.loc[home_team, "losses"] += 1
        elif result == "tie":
            simulated_standings.loc[home_team, "ties"] += 1
            simulated_standings.loc[away_team, "ties"] += 1
    simulated_standings["win_pct"] = simulated_standings["wins"] / (
        simulated_standings["wins"] + simulated_standings["losses"] + simulated_standings["ties"]
    )
    return simulated_standings

# Function to process seeding impact for a single conference
def process_conference_standings(conference_name, standings, games):
    standings_week_17 = standings[standings["after_week"] == 17].set_index("team")
    seeding_impact = {}

    for _, game in games.iterrows():
        home_team = game["home_team"]
        away_team = game["away_team"]
        game_id = game.name

        # Check if both teams are in the standings
        if home_team not in standings_week_17.index or away_team not in standings_week_17.index:
            print(f"Skipping {conference_name} game: {home_team} vs {away_team} - Teams not in standings")
            continue

        # Simulate possible outcomes
        outcomes = ["home_win", "away_win", "tie"]

        # Get the original seeds for the teams in this game
        original_seeds = standings_week_17.loc[[home_team, away_team], "seed"].to_dict()

        # Initialize variable to check if seed changes for these teams
        home_seed_changes = False
        away_seed_changes = False

        for outcome in outcomes:
            # Simulate standings for this outcome
            simulated_standings = simulate_standings_with_outcome(
                standings_week_17.copy(), games, {game_id: outcome}
            )
            # Re-rank standings
            simulated_standings.sort_values(
                by=["win_pct", "div_wins", "conf_wins", "sov"], ascending=[False, False, False, False], inplace=True
            )
            simulated_standings["seed"] = range(1, len(simulated_standings) + 1)
            simulated_seeds = simulated_standings.loc[[home_team, away_team], "seed"].to_dict()

            # Check if seeds for home_team or away_team change
            if simulated_seeds.get(home_team) != original_seeds.get(home_team):
                home_seed_changes = True
            if simulated_seeds.get(away_team) != original_seeds.get(away_team):
                away_seed_changes = True

            # If both seeds are resolved to change, stop simulating
            if home_seed_changes and away_seed_changes:
                break

        # Record result for each team in the game
        seeding_impact[home_team] = "Y" if home_seed_changes else "N"
        seeding_impact[away_team] = "Y" if away_seed_changes else "N"

    # Create output DataFrame for this conference
    seeding_impact_df = pd.DataFrame.from_dict(seeding_impact, orient="index", columns=["seeding_impact"]).reset_index()
    seeding_impact_df.rename(columns={"index": "team"}, inplace=True)
    seeding_impact_df["conference"] = conference_name
    return seeding_impact_df

# Loop over all years
for year in years:
    print(f"Processing year {year}...")

    # Determine the cutoff week (17 or 18)
    cutoff_week = 18 if year >= 2021 else 17

    # Load the standings and games
    afc_standings = pd.read_csv(f"afc_playoff_standings_{year}.csv")
    nfc_standings = pd.read_csv(f"nfc_playoff_standings_{year}.csv")
    games_week = nfl.import_schedules([year])
    games_week = games_week[(games_week["week"] == cutoff_week) & (games_week["game_type"] == "REG")]

    # Normalize team abbreviations
    afc_standings["team"] = afc_standings["team"].replace(team_mapping)
    nfc_standings["team"] = nfc_standings["team"].replace(team_mapping)
    games_week["home_team"] = games_week["home_team"].replace(team_mapping)
    games_week["away_team"] = games_week["away_team"].replace(team_mapping)

    # Filter games by conference
    afc_games = games_week[
        (games_week["home_team"].isin(afc_standings["team"])) |
        (games_week["away_team"].isin(afc_standings["team"]))
    ]
    nfc_games = games_week[
        (games_week["home_team"].isin(nfc_standings["team"])) |
        (games_week["away_team"].isin(nfc_standings["team"]))
    ]

    # Process seeding impact for both conferences
    afc_seeding_impact = process_conference_standings("AFC", afc_standings, afc_games)
    nfc_seeding_impact = process_conference_standings("NFC", nfc_standings, nfc_games)

    # Combine results
    seeding_impact_combined = pd.concat([afc_seeding_impact, nfc_seeding_impact])

    # Save to CSV with correct week in filename
    output_filename = f"week_{cutoff_week}_seeding_impact_combined_{year}.csv"
    seeding_impact_combined.to_csv(output_filename, index=False)

    print(f"Finished processing year {year}.")
