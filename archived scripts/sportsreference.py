import nfl_data_py as nfl
import pandas as pd

# Load input data
input_file = 'playoff_summary_2023.csv'
output_file = 'NFL Playoff Teams Final Game Results Updated_2023.csv'
df = pd.read_csv(input_file)

# New columns
df['Rested_3+'] = 'N'   # default
df['Rested_QB'] = 'N'   # default

for idx, (abbreviation, year, bye_status) in enumerate(zip(df["Abbreviation"], df["Year"], df["Bye?"])):
    try:
        print(f"Processing: Team={abbreviation}, Year={year}, Bye={bye_status}")

        # Fetch weekly rosters for the given year
        weekly_rosters = nfl.import_weekly_rosters([int(year)])
        print(f"Successfully fetched weekly rosters for {year}")

        # Check available teams
        available_teams = weekly_rosters["team"].unique()
        print(f"Available teams in {year}: {available_teams}")
        if abbreviation not in available_teams:
            print(f"Abbreviation mismatch or missing data for {abbreviation} in {year}. Skipping.")
            continue

        # Filter the roster for this team
        team_roster = weekly_rosters[weekly_rosters["team"] == abbreviation]
        if team_roster.empty:
            print(f"No roster data found for team: {abbreviation} in year: {year}. Skipping.")
            continue

        # Determine which weeks to check based on year + bye_status
        if int(year) >= 2021 and bye_status == 'Y':
            weeks_to_check = [15, 16, 17, 18, 20]  # Bye team in 18-game seasons
        elif int(year) >= 2021 and bye_status == 'N':
            weeks_to_check = [15, 16, 17, 18, 19]  # Non-bye in 18-game seasons
        elif int(year) < 2021 and bye_status == 'Y':
            weeks_to_check = [16, 17, 19]          # Bye team in 17-game seasons
        else:
            weeks_to_check = [16, 17, 18]          # Non-bye in 17-game seasons

        print(f"Weeks to check for {abbreviation} in {year}: {weeks_to_check}")

        # Filter the relevant weeks
        filtered_weeks = team_roster[team_roster["week"].isin(weeks_to_check)]
        available_weeks = team_roster["week"].unique()
        print(f"Available weeks for {abbreviation} in {year}: {available_weeks}")
        if filtered_weeks.empty:
            print(f"No data for weeks {weeks_to_check} for team: {abbreviation} in year: {year}. Skipping.")
            continue

        # ---------------------------
        # PART A: Rested_3+ logic
        # ---------------------------
        # Pivot table for checking pattern among *all positions*
        player_status = filtered_weeks.pivot_table(
            index="jersey_number",
            columns="week",
            values="status",
            aggfunc="first"
        )

        # Same pattern checks
        if int(year) >= 2021 and bye_status == 'Y':
            # e.g. 17 => ACT, 18 => not ACT, 20 => ACT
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

        num_matching_players = matching_players.shape[0]
        df.loc[idx, 'Rested_3+'] = 'Y' if num_matching_players >= 3 else 'N'

        # ---------------------------
        # PART B: Rested_QB logic
        # ---------------------------
        # Filter only QBs from filtered_weeks
        qbs_filtered = filtered_weeks[filtered_weeks["position"] == "QB"]
        if qbs_filtered.empty:
            # No QBs in those weeks => can't meet the pattern => "N"
            df.loc[idx, "Rested_QB"] = "N"
        else:
            qb_status = qbs_filtered.pivot_table(
                index="jersey_number",
                columns="week",
                values="status",
                aggfunc="first"
            )
            # Apply the same pattern, but for QBs only
            if int(year) >= 2021 and bye_status == 'Y':
                matching_qbs = qb_status[
                    (qb_status.get(17) == "ACT") &
                    (qb_status.get(18) != "ACT") &
                    (qb_status.get(20) == "ACT")
                ]
            elif int(year) >= 2021 and bye_status == 'N':
                matching_qbs = qb_status[
                    (qb_status.get(17) == "ACT") &
                    (qb_status.get(18) != "ACT") &
                    (qb_status.get(19) == "ACT")
                ]
            elif int(year) < 2021 and bye_status == 'Y':
                matching_qbs = qb_status[
                    (qb_status.get(16) == "ACT") &
                    (qb_status.get(17) != "ACT") &
                    (qb_status.get(19) == "ACT")
                ]
            else:
                matching_qbs = qb_status[
                    (qb_status.get(16) == "ACT") &
                    (qb_status.get(17) != "ACT") &
                    (qb_status.get(18) == "ACT")
                ]

            # If at least 1 QB meets the pattern => "Y", else => "N"
            df.loc[idx, "Rested_QB"] = "Y" if matching_qbs.shape[0] >= 1 else "N"

        # For debugging
        print(f"Team={abbreviation}, Year={year}, Bye={bye_status},\n"
              f"  Matching Players: {num_matching_players}, Rested_3+={df.loc[idx,'Rested_3+']},\n"
              f"  Rested_QB={df.loc[idx,'Rested_QB']}")

    except Exception as e:
        print(f"Error processing roster for {abbreviation} in {year}: {e}")

# Save the updated DataFrame
df.to_csv(output_file, index=False)
print(f"Updated data saved to {output_file}")
