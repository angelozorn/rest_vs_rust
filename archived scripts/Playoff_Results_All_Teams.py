import nfl_data_py as nfl
import pandas as pd

# Load input data
input_file = 'NFL Playoff Teams Final Game Results.csv'
output_file = 'NFL Playoff Teams Final Game Results Updated.csv'
df = pd.read_csv(input_file)

# Add a new column for the result
df['Rested_3+'] = 'N'  # Default to 'N'

# Define a mapping for historical and current abbreviations
team_abbreviation_map = {
    "CLE": ["CLV", "CLE"],  # Cleveland
    "HOU": ["HST", "HOU"],  # Houston
    "BAL": ["BLT", "BAL"],  # Baltimore
    "LAR": ["SL", "LA", "LAR"]  # Los Angeles Rams / St. Louis Rams
}

for idx, (abbreviation, year, bye_status) in enumerate(zip(df["Abbreviation"], df["Year"], df["Bye?"])):
    try:
        print(f"Processing: Team={abbreviation}, Year={year}, Bye={bye_status}")
        
        # Fetch weekly rosters for the given year
        weekly_rosters = nfl.import_weekly_rosters([int(year)])
        print(f"Successfully fetched weekly rosters for {year}")

        # Check available teams in the roster data
        available_teams = weekly_rosters["team"].unique()
        print(f"Available teams in {year}: {available_teams}")

        # Adjust abbreviation for historical data
        possible_abbreviations = team_abbreviation_map.get(abbreviation, [abbreviation])
        team_roster = weekly_rosters[weekly_rosters["team"].isin(possible_abbreviations)]
        if team_roster.empty:
            print(f"No roster data found for team: {abbreviation} in year: {year}. Possible abbreviations: {possible_abbreviations}")
            continue

        # Determine the season format and bye logic
        if int(year) >= 2021 and bye_status == 'Y':
            weeks_to_check = [15, 16, 17, 18, 20]  # Bye team for 18-game seasons
        elif int(year) >= 2021 and bye_status == 'N':
            weeks_to_check = [15, 16, 17, 18, 19]  # Non-bye team for 18-game seasons
        elif int(year) < 2021 and bye_status == 'Y':
            weeks_to_check = [16, 17, 19]  # Bye team for 17-game seasons
        else:
            weeks_to_check = [16, 17, 18]  # Non-bye team for 17-game seasons
        print(f"Weeks to check for {abbreviation} in {year}: {weeks_to_check}")

        # Filter for the relevant weeks
        filtered_weeks = team_roster[team_roster["week"].isin(weeks_to_check)]
        available_weeks = team_roster["week"].unique()
        print(f"Available weeks for {abbreviation} in {year}: {available_weeks}")
        if filtered_weeks.empty:
            print(f"No data for weeks {weeks_to_check} for team: {abbreviation} in year: {year}. Skipping.")
            continue

        # Pivot table for easier checking of player statuses by week
        player_status = filtered_weeks.pivot_table(
            index="jersey_number", 
            columns="week", 
            values="status", 
            aggfunc="first"
        )

        # Apply conditions based on the weeks
        if int(year) >= 2021 and bye_status == 'Y':
            matching_players = player_status[
                (player_status.get(17) == "ACT") & 
                (player_status.get(18) != "ACT") & 
                (player_status.get(20) == "ACT")
            ]
        elif int(year) >= 2021 and bye_status == 'N':
            matching_players = player_status[
                (player_status.get(17) == "ACT") & 
                (player_status.get(18) != "ACT") & 
                (player_status.get(19) == "ACT")
            ]
        elif int(year) < 2021 and bye_status == 'Y':
            matching_players = player_status[
                (player_status.get(16) == "ACT") & 
                (player_status.get(17) != "ACT") & 
                (player_status.get(19) == "ACT")
            ]
        else:
            matching_players = player_status[
                (player_status.get(16) == "ACT") & 
                (player_status.get(17) != "ACT") & 
                (player_status.get(18) == "ACT")
            ]

        # Count the number of matching players
        num_matching_players = matching_players.shape[0]

        # Append "Y" or "N" based on the count
        df.loc[idx, 'Rested_3+'] = 'Y' if num_matching_players >= 3 else 'N'

        # Display the result for debugging
        print(f"Team: {abbreviation}, Year: {year}, Bye: {bye_status}, Matching Players: {num_matching_players}, Rested 3+: {df.loc[idx, 'Rested_3+']}")

    except Exception as e:
        print(f"Error processing roster for {abbreviation} in {year}: {e}")

# Save the updated DataFrame to a new CSV file
df.to_csv(output_file, index=False)
print(f"Updated data saved to {output_file}")
