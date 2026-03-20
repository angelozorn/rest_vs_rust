import pandas as pd
from collections import defaultdict
from team_mapping import team_mapping  # <-- ensure team_mapping.py is in the same folder

def analyze_playoff_teams(
    input_file="NFL 2023 Weekly Results.csv",
    output_file="playoff_summary_2023.csv",
    default_year=2023
):
    """
    Reads 'NFL 2023 Weekly Results.csv', filters to playoff games
    (WildCard, Division, ConfChamp, SuperBowl), and computes each
    playoff team's:
      - total playoff wins, losses, games
      - final (deepest) round
      - first playoff round (accounting for byes)
      - first playoff score (e.g. "27-24" or "24-27")
      - Bye (Y/N) [renamed to "Bye?"]
      - Abbreviation (from team_mapping)
      - Year (defaults to 2023, can be changed by default_year param)

    Outputs a summary CSV.
    """

    # 1) Read the CSV
    df = pd.read_csv(input_file)

    # 2) Identify which rows are playoff games
    #    (WildCard, Division, ConfChamp, SuperBowl)
    postseason_rounds = ["WildCard", "Division", "ConfChamp", "SuperBowl"]
    df_post = df[df["Week"].isin(postseason_rounds)].copy()
    if df_post.empty:
        print("No postseason rows found in", input_file)
        return

    # 3) Assign numeric rank for each playoff round (for sorting logic)
    round_rank = {
        "WildCard": 1,
        "Division": 2,
        "ConfChamp": 3,
        "SuperBowl": 4
    }
    df_post["RoundRank"] = df_post["Week"].map(round_rank)

    # 4) Sort ascending by RoundRank => earliest round first
    df_post.sort_values("RoundRank", ascending=True, inplace=True)

    # 5) We'll store each team's playoff info in a dict
    info = defaultdict(lambda: {
        "wins": 0,
        "losses": 0,
        "rounds": [],
        "first_playoff_round": None,
        "first_playoff_score": None  # e.g. "27-24" or "24-27"
    })

    # 6) Single pass over sorted postseason DataFrame
    for _, row in df_post.iterrows():
        round_name = row["Week"]  # e.g. "WildCard"
        winner = row["Winner/tie"]
        loser = row["Loser/tie"]
        ptsW = row["PtsW"]  # winner's points
        ptsL = row["PtsL"]  # loser's points

        # Update winner
        info[winner]["wins"] += 1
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

    # 7) For each team, figure out the “deepest round” they reached
    def get_deepest_round(round_list):
        if not round_list:
            return None
        numeric_ranks = [round_rank[r] for r in round_list]
        max_rank = max(numeric_ranks)
        for r_name, r_val in round_rank.items():
            if r_val == max_rank:
                return r_name
        return None

    # 8) Build final summary
    rows = []
    all_playoff_teams = sorted(info.keys())

    for tm in all_playoff_teams:
        w = info[tm]["wins"]
        l = info[tm]["losses"]
        r_list = info[tm]["rounds"]
        deepest = get_deepest_round(r_list)
        first_round = info[tm]["first_playoff_round"]
        first_score = info[tm]["first_playoff_score"]

        # Determine "Bye?" based on the first playoff round:
        # If first is "Division" => Bye?=Y
        # If first is "WildCard" => Bye?=N
        # Otherwise => N
        if first_round == "Division":
            bye_val = "Y"
        else:
            bye_val = "N"

        rows.append({
            "Team": tm,
            "Playoff_Wins": w,
            "Playoff_Losses": l,
            "Playoff_Games": w + l,
            "Deepest_Round": deepest,
            "First_Playoff_Round": first_round,
            "First_Playoff_Score": first_score,
            "Bye?": bye_val
        })

    summary_df = pd.DataFrame(rows)
    # Sort
    summary_df.sort_values(["Playoff_Wins", "Playoff_Losses", "Team"], 
                           ascending=[False, True, True], 
                           inplace=True)

    # 9) Now let's map the full team name to an abbreviation
    #    using team_mapping from your team_mapping.py
    def map_to_abbrev(full_name):
        return team_mapping.get(full_name, None)  # or "UNK" if not found

    summary_df["Abbreviation"] = summary_df["Team"].apply(map_to_abbrev)

    # 10) Add "Year" column, default to the parameter default_year
    summary_df["Year"] = default_year

    # 11) Save to CSV
    summary_df.to_csv(output_file, index=False)
    print(f"Created {output_file}. Sample:")
    print(summary_df.head(10))

if __name__ == "__main__":
    analyze_playoff_teams()
