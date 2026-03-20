import pandas as pd
import nfl_data_py as nfl
from collections import defaultdict
import os

########################
# 1) Create playoff summary
########################

def create_playoff_summary(df_input):
    """
    Filters for postseason games (WildCard, Division, ConfChamp, SuperBowl),
    building columns:
      - Team, Playoff_Wins, Playoff_Losses, Playoff_Games,
        Deepest_Round, First_Playoff_Round, First_Playoff_Score, Bye?
    Returns a summary DataFrame.
    """
    postseason_rounds = ["WildCard", "Division", "ConfChamp", "SuperBowl"]
    df_post = df_input[df_input["Week"].isin(postseason_rounds)].copy()
    if df_post.empty:
        print("No postseason rows found in the input.")
        return pd.DataFrame()

    round_rank = {
        "WildCard": 1,
        "Division": 2,
        "ConfChamp": 3,
        "SuperBowl": 4
    }
    df_post["RoundRank"] = df_post["Week"].map(round_rank)
    df_post.sort_values("RoundRank", ascending=True, inplace=True)

    info = defaultdict(lambda: {
        "wins": 0,
        "losses": 0,
        "rounds": [],
        "first_playoff_round": None,
        "first_playoff_score": None
    })

    for _, row in df_post.iterrows():
        round_name = row["Week"]
        winner     = row["Winner/tie"]
        loser      = row["Loser/tie"]
        ptsW       = row["PtsW"]
        ptsL       = row["PtsL"]

        # Update winner
        info[winner]["wins"]  += 1
        info[winner]["rounds"].append(round_name)
        if info[winner]["first_playoff_round"] is None:
            info[winner]["first_playoff_round"] = round_name
            info[winner]["first_playoff_score"] = f"{ptsW}-{ptsL}"

        # Update loser
        info[loser]["losses"] += 1
        info[loser]["rounds"].append(round_name)
        if info[loser]["first_playoff_round"] is None:
            info[loser]["first_playoff_round"] = round_name
            info[loser]["first_playoff_score"] = f"{ptsL}-{ptsW}"

    def get_deepest_round(r_list):
        if not r_list:
            return None
        round_rank_map = {
            "WildCard": 1,
            "Division": 2,
            "ConfChamp": 3,
            "SuperBowl": 4
        }
        numeric_ranks = [round_rank_map[r] for r in r_list]
        mx = max(numeric_ranks)
        for rn, rv in round_rank_map.items():
            if rv == mx:
                return rn
        return None

    rows = []
    all_teams = sorted(info.keys())
    for tm in all_teams:
        w = info[tm]["wins"]
        l = info[tm]["losses"]
        r_list = info[tm]["rounds"]
        deepest = get_deepest_round(r_list)
        first_rd = info[tm]["first_playoff_round"]
        first_sc = info[tm]["first_playoff_score"]

        # "Bye?" => "Y" if first_rd == "Division", else "N"
        if first_rd == "Division":
            bye_val = "Y"
        else:
            bye_val = "N"

        rows.append({
            "Team": tm,
            "Playoff_Wins": w,
            "Playoff_Losses": l,
            "Playoff_Games": w + l,
            "Deepest_Round": deepest,
            "First_Playoff_Round": first_rd,
            "First_Playoff_Score": first_sc,
            "Bye?": bye_val
        })

    summary_df = pd.DataFrame(rows)
    summary_df.sort_values(["Playoff_Wins","Playoff_Losses","Team"],
                           ascending=[False,True,True],
                           inplace=True)
    return summary_df

########################
# 2) Add abbreviation + year
########################

def add_abbreviation_and_year(summary_df, team_mapping_dict, the_year):
    """
    Maps 'Team' => 'Abbreviation' from 'team_mapping_dict',
    sets 'Year' = the_year,
    forcibly converts 'LAR' => 'LA' if the_year=2023,
    and 'LV' => 'OAK' if the_year < 2020, to fix Raiders mismatch.
    """
    def map_to_abbrev(full_team_name):
        return team_mapping_dict.get(full_team_name, None)

    summary_df["Abbreviation"] = summary_df["Team"].apply(map_to_abbrev)
    summary_df["Year"] = the_year

    # Rams fix for 2023
    mask_lar_2023 = (summary_df["Abbreviation"] == "LAR") & (summary_df["Year"] == 2023)
    summary_df.loc[mask_lar_2023, "Abbreviation"] = "LA"

    # Raiders fix for older years: "LV" => "OAK" if year < 2020
    mask_raiders_legacy = (summary_df["Abbreviation"] == "LV") & (summary_df["Year"] < 2020)
    summary_df.loc[mask_raiders_legacy, "Abbreviation"] = "OAK"

    mask_chargers_legacy = (summary_df["Abbreviation"] == "LAC") & (summary_df["Year"] < 2017)
    summary_df.loc[mask_chargers_legacy, "Abbreviation"] = "SD"

    mask_rams_2003 = (summary_df["Abbreviation"] == "STL") & (summary_df["Year"] < 2016)
    summary_df.loc[mask_rams_2003, "Abbreviation"] = "SL"

    summary_df.loc[summary_df["Team"]=="Washington Redskins","Team"] = "Washington Commanders"

    return summary_df

########################
# 3) Add rested columns
########################

def add_rested_columns(summary_df, out_file):
    """
    For each row => references ["Abbreviation","Year","Bye?"].
    We'll call nfl.import_weekly_rosters(year), pivot for (ACT => not ACT => ACT).
    Fills:
      - Rested_3+  => Y if >=3 players match pattern
      - Rested_QB  => Y if >=1 QB matches pattern
      - Double_Bye => Y if (Bye? == Y) & (Rested_3+ == Y) & (Rested_QB == Y)
    Then saves final CSV to out_file.
    """
    import nfl_data_py as nfl

    summary_df["Rested_3+"]  = "N"
    summary_df["Rested_QB"]  = "N"
    summary_df["Double_Bye"] = "N"

    for idx, row in summary_df.iterrows():
        abbreviation = row["Abbreviation"]
        year         = row["Year"]
        bye_status   = row["Bye?"]
        team_label   = row["Team"]

        if not abbreviation or pd.isna(abbreviation):
            print(f"No abbreviation for team {team_label}, skipping.")
            continue

        print(f"\nProcessing: Team={team_label} => {abbreviation}, Year={year}, Bye={bye_status}")
        try:
            weekly_rosters = nfl.import_weekly_rosters([int(year)])
            available_teams = weekly_rosters["team"].unique()
            print(f"Available teams in {year}: {available_teams}")

            if abbreviation not in available_teams:
                print(f"Mismatch or missing data for {abbreviation} in {year}, skipping.")
                continue

            # Filter for this team
            team_roster = weekly_rosters[weekly_rosters["team"] == abbreviation]
            if team_roster.empty:
                print(f"No roster data for {abbreviation} in {year}, skipping.")
                continue

            # Determine the weeks to check
            if year >= 2021 and bye_status == "Y":
                weeks_to_check = [15,16,17,18,20]
            elif year >= 2021 and bye_status == "N":
                weeks_to_check = [15,16,17,18,19]
            elif year < 2021 and bye_status == "Y":
                weeks_to_check = [16,17,19]
            else:
                weeks_to_check = [16,17,18]

            filtered_weeks = team_roster[team_roster["week"].isin(weeks_to_check)]
            if filtered_weeks.empty:
                print(f"No data for {abbreviation} in weeks {weeks_to_check}, skipping.")
                continue

            # PART A: Rested_3+
            player_status = filtered_weeks.pivot_table(
                index="jersey_number",
                columns="week",
                values="status",
                aggfunc="first"
            )

            if year >= 2021 and bye_status == "Y":
                mp = player_status[
                    (player_status.get(17) == "ACT") &
                    (player_status.get(18) != "ACT") &
                    (player_status.get(20) == "ACT")
                ]
            elif year >= 2021 and bye_status == "N":
                mp = player_status[
                    (player_status.get(17) == "ACT") &
                    (player_status.get(18) != "ACT") &
                    (player_status.get(19) == "ACT")
                ]
            elif year < 2021 and bye_status == "Y":
                mp = player_status[
                    (player_status.get(16) == "ACT") &
                    (player_status.get(17) != "ACT") &
                    (player_status.get(19) == "ACT")
                ]
            else:
                mp = player_status[
                    (player_status.get(16) == "ACT") &
                    (player_status.get(17) != "ACT") &
                    (player_status.get(18) == "ACT")
                ]

            rested_3plus = "Y" if mp.shape[0] >= 3 else "N"
            summary_df.loc[idx, "Rested_3+"] = rested_3plus

            # PART B: Rested_QB
            qbs_filtered = filtered_weeks[filtered_weeks["position"] == "QB"]
            if qbs_filtered.empty:
                summary_df.loc[idx, "Rested_QB"] = "N"
            else:
                qb_status = qbs_filtered.pivot_table(
                    index="jersey_number",
                    columns="week",
                    values="status",
                    aggfunc="first"
                )
                if year >= 2021 and bye_status == "Y":
                    qb_match = qb_status[
                        (qb_status.get(17) == "ACT") &
                        (qb_status.get(18) != "ACT") &
                        (qb_status.get(20) == "ACT")
                    ]
                elif year >= 2021 and bye_status == "N":
                    qb_match = qb_status[
                        (qb_status.get(17) == "ACT") &
                        (qb_status.get(18) != "ACT") &
                        (qb_status.get(19) == "ACT")
                    ]
                elif year < 2021 and bye_status == "Y":
                    qb_match = qb_status[
                        (qb_status.get(16) == "ACT") &
                        (qb_status.get(17) != "ACT") &
                        (qb_status.get(19) == "ACT")
                    ]
                else:
                    qb_match = qb_status[
                        (qb_status.get(16) == "ACT") &
                        (qb_status.get(17) != "ACT") &
                        (qb_status.get(18) == "ACT")
                    ]

                rested_qb = "Y" if qb_match.shape[0] >= 1 else "N"
                summary_df.loc[idx, "Rested_QB"] = rested_qb

            # PART C: Double_Bye => Y if (Bye?=="Y") & (Rested_3+=="Y") & (Rested_QB=="Y")
            if (bye_status == "Y") and (rested_3plus == "Y") and (summary_df.loc[idx, "Rested_QB"] == "Y"):
                summary_df.loc[idx, "Double_Bye"] = "Y"
            else:
                summary_df.loc[idx, "Double_Bye"] = "N"

            print(f" => Team={team_label}: {abbreviation}, Year={year}, Bye={bye_status}\n"
                  f"    Rested_3+={rested_3plus}, Rested_QB={summary_df.loc[idx,'Rested_QB']}, "
                  f"Double_Bye={summary_df.loc[idx,'Double_Bye']}")

        except Exception as e:
            print(f"Error processing roster for {abbreviation} in {year}: {e}")

    summary_df.to_csv(out_file, index=False)
    print(f"\nSaved updated file => {out_file}")


########################
# 4) Merge with "playoff_standings_final_{year}.csv"
########################

def merge_final_results(standings_file, updated_file, output_merged, the_year):
    """
    Reads:
      - e.g. 'playoff_standings_final_{year}.csv' (with 'team' column)
      - e.g. 'NFL Playoff Teams Final Game Results Updated_{year}.csv' (with 'Abbreviation' column)
    We'll unify the Rams mismatch and also do a Raiders mismatch fix for older years.
    Then do an INNER JOIN on team==Abbreviation.
    Saves to output_merged.
    """
    df1 = pd.read_csv(standings_file)
    df2 = pd.read_csv(updated_file)

    # Rams fix: if your 'team' col has "LAR" but df2 has "LA" => unify
    df2.loc[df2["Abbreviation"] == "LA", "Abbreviation"] = "LAR"

    if the_year < 2017:
        df1.loc[df1["team"] == "LAR", "team"] = "SL"
        df2.loc[df2["Abbreviation"] == "LAR", "Abbreviation"] = "SL"

    if the_year < 2016:
        df1.loc[df1["team"] == "LAC", "team"] = "SD"
        df2.loc[df2["Abbreviation"] == "LAC", "Abbreviation"] = "SD"

    # Raiders fix if the_year < 2020
    if the_year < 2020:
        # If the standings file uses "LV" for 2002, unify to "OAK"
        df1.loc[df1["team"] == "LV", "team"] = "OAK"
        # If the updated file also might have "LV", unify that
        df2.loc[df2["Abbreviation"] == "LV", "Abbreviation"] = "OAK"

    merged = pd.merge(
        df1,
        df2,
        how="inner",
        left_on="team",
        right_on="Abbreviation"
    )

    merged.to_csv(output_merged, index=False)
    print(f"Merged result => {output_merged}, rows={merged.shape[0]}")


########################
# Main script
########################

def main():
    # years we want to process
    years = range(2002, 2024)

    team_mapping_dict = {
        "Los Angeles Rams": "LAR",
        "Detroit Lions": "DET",
        "Kansas City Chiefs": "KC",
        "Atlanta Falcons": "ATL",
        "Carolina Panthers": "CAR",
        "Cleveland Browns": "CLE",
        "Cincinnati Bengals": "CIN",
        "Jacksonville Jaguars": "JAX",
        "Indianapolis Colts": "IND",
        "Washington Commanders": "WAS",
        "Washington Redskins": "WAS",
        "Washington Football Team": "WAS",
        "Arizona Cardinals": "ARI",
        "Baltimore Ravens": "BAL",
        "Houston Texans": "HOU",
        "Tampa Bay Buccaneers": "TB",
        "Minnesota Vikings": "MIN",
        "New Orleans Saints": "NO",
        "Tennessee Titans": "TEN",
        "San Francisco 49ers": "SF",
        "Pittsburgh Steelers": "PIT",
        "Green Bay Packers": "GB",
        "Chicago Bears": "CHI",
        "Las Vegas Raiders": "LV",    # In modern sense
        "Denver Broncos": "DEN",
        "Miami Dolphins": "MIA",
        "Los Angeles Chargers": "LAC",
        "Philadelphia Eagles": "PHI",
        "New England Patriots": "NE",
        "Seattle Seahawks": "SEA",
        "Dallas Cowboys": "DAL",
        "New York Giants": "NYG",
        "New York Jets": "NYJ",
        "Buffalo Bills": "BUF",
        "St. Louis Rams": "STL",
        "San Diego Chargers": "SD",
        "Oakland Raiders": "OAK",    # For older data
        "Houston Oilers": "HOU_OILERS"
    }

    for year in years:
        print(f"\n===== Processing {year} =====\n")

        # Step A: read NFL {year} Weekly Results.csv
        input_file = os.path.join("files", f"NFL {year} Weekly Results.csv")
        try:
            df_all_weeks = pd.read_csv(input_file)
        except FileNotFoundError:
            print(f"File not found: {input_file}, skipping {year}.")
            continue

        print(f"Loaded {df_all_weeks.shape[0]} rows from '{input_file}'...")

        # Step B: create playoff summary
        summary_df = create_playoff_summary(df_all_weeks)
        if summary_df.empty:
            print(f"No playoff summary found for year {year}, skipping.")
            continue

        # Step C: add abbreviations + year
        summary_df = add_abbreviation_and_year(summary_df, team_mapping_dict, year)

        # Step D: add rested columns => "NFL Playoff Teams Final Game Results Updated_{year}.csv"
        updated_file = f"NFL Playoff Teams Final Game Results Updated_{year}.csv"
        add_rested_columns(summary_df, updated_file)

        # Step E: merge => "playoff_standings_final_{year}.csv" => "merged_playoff_results_{year}.csv"
        standings_file = f"playoff_standings_final_{year}.csv"
        merged_file    = f"merged_playoff_results_{year}.csv"
        try:
            merge_final_results(
                standings_file=standings_file,
                updated_file=updated_file,
                output_merged=merged_file,
                the_year=year  # We'll pass the year to fix Raiders
            )
        except FileNotFoundError:
            print(f"Standings file not found: {standings_file}, skipping merge for {year}.")


if __name__=="__main__":
    main()
