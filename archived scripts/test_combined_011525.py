import nfl_data_py as nfl
import pandas as pd
import numpy as np
import functools

# =========================
#        SHARED DATA
# =========================

years = range(2019, 2024)

team_mapping = {
    "STL": "LAR", "SD": "LAC", "OAK": "LV", "HST": "HOU",
    "CLV": "CLE", "BLT": "BAL", "LA": "LAR",
    # If older data uses "NY" for Giants, you might do: "NY": "NYG"
}

divisions = {
    "AFC East":  ["BUF", "MIA", "NE",  "NYJ"],
    "AFC North": ["BAL", "CIN", "CLE", "PIT"],
    "AFC South": ["HOU", "IND", "JAX", "TEN"],
    "AFC West":  ["DEN", "KC",  "LV",  "LAC"],
    "NFC East":  ["DAL", "NYG", "PHI", "WAS"],
    "NFC North": ["CHI", "DET", "GB",  "MIN"],
    "NFC South": ["ATL", "CAR", "NO",  "TB"],
    "NFC West":  ["ARI", "LAR", "SF",  "SEA"],
}

team_divisions = {
    team: div_name
    for div_name, teams_ in divisions.items()
    for team in teams_
}


# =========================
#     HELPER FUNCTIONS
# =========================

def seeds_different(old_val, new_val):
    """
    Safely compare two seed values (may be int or pd.NA).
    Returns True if they differ, False otherwise.
    """
    if pd.isna(old_val) and pd.isna(new_val):
        return False
    if pd.isna(old_val) != pd.isna(new_val):
        return True
    return old_val != new_val


def did_teamA_beat_teamB(schedule_df, A, B):
    """
    Returns True if A was strictly better H2H (e.g. 1-0),
    ignoring splits or no matchups.
    """
    h2h = schedule_df[
        ((schedule_df["home_team"] == A) & (schedule_df["away_team"] == B)) |
        ((schedule_df["home_team"] == B) & (schedule_df["away_team"] == A))
    ]
    a_wins = 0
    b_wins = 0
    for _, g in h2h.iterrows():
        ht, at = g["home_team"], g["away_team"]
        hs, as_ = g["home_score"], g["away_score"]
        if pd.isna(hs) or pd.isna(as_):
            continue
        if hs > as_:
            if ht == A: 
                a_wins +=1
            else:
                b_wins +=1
        elif as_ > hs:
            if at == A:
                a_wins +=1
            else:
                b_wins +=1
    return (a_wins > b_wins)


def compare_common_games(schedule_df, A, B):
    """
    Return -1 if A is better in common games, 
    +1 if B is better, 
    0 if tie or <4 common opponents.
    """
    a_games = schedule_df[
        ((schedule_df["home_team"]==A) | (schedule_df["away_team"]==A)) &
        (schedule_df["game_type"]=="REG")
    ]
    b_games = schedule_df[
        ((schedule_df["home_team"]==B) | (schedule_df["away_team"]==B)) &
        (schedule_df["game_type"]=="REG")
    ]

    a_opponents = set()
    for _, g in a_games.iterrows():
        if g["home_team"]==A:
            a_opponents.add(g["away_team"])
        else:
            a_opponents.add(g["home_team"])

    b_opponents = set()
    for _, g in b_games.iterrows():
        if g["home_team"]==B:
            b_opponents.add(g["away_team"])
        else:
            b_opponents.add(g["home_team"])

    common_opp = a_opponents.intersection(b_opponents)
    if len(common_opp) < 4:
        return 0  # skip, no advantage

    # A's record vs common opp
    a_wins=0; a_losses=0; a_ties=0
    for _, row in a_games.iterrows():
        opp = row["away_team"] if (row["home_team"]==A) else row["home_team"]
        if opp not in common_opp:
            continue
        hs, as_ = row["home_score"], row["away_score"]
        if pd.isna(hs) or pd.isna(as_):
            continue
        if row["home_team"]==A and hs>as_:
            a_wins+=1
        elif row["away_team"]==A and as_>hs:
            a_wins+=1
        elif hs==as_:
            a_ties+=1
        else:
            a_losses+=1

    # B's record vs common opp
    b_wins=0; b_losses=0; b_ties=0
    for _, row in b_games.iterrows():
        opp = row["away_team"] if (row["home_team"]==B) else row["home_team"]
        if opp not in common_opp:
            continue
        hs, as_ = row["home_score"], row["away_score"]
        if pd.isna(hs) or pd.isna(as_):
            continue
        if row["home_team"]==B and hs>as_:
            b_wins+=1
        elif row["away_team"]==B and as_>hs:
            b_wins+=1
        elif hs==as_:
            b_ties+=1
        else:
            b_losses+=1

    a_cg_winpct = (a_wins + 0.5*a_ties)/(a_wins + a_losses + a_ties) if (a_wins+a_losses+a_ties)>0 else 0
    b_cg_winpct = (b_wins + 0.5*b_ties)/(b_wins + b_losses + b_ties) if (b_wins+b_losses+b_ties)>0 else 0

    if abs(a_cg_winpct - b_cg_winpct)>1e-9:
        return -1 if (a_cg_winpct>b_cg_winpct) else 1
    return 0


def compare_teams(teamA, teamB, schedule_df):
    """
    Extended 2-team comparator with:
     1) Win pct
     2) Head-to-head
     3) Record in common games (if >=4 common opp)
     4) conf_wins
     5) SoV
     6) Fallback alphabetical
    """
    # Step 1: win_pct
    diff = teamB["win_pct"] - teamA["win_pct"]
    if abs(diff)>1e-9:
        return -1 if diff<0 else 1

    # Step 2: head-to-head
    if did_teamA_beat_teamB(schedule_df, teamA["team"], teamB["team"]):
        return -1
    if did_teamA_beat_teamB(schedule_df, teamB["team"], teamA["team"]):
        return 1

    # Step 3: common games
    cg_result = compare_common_games(schedule_df, teamA["team"], teamB["team"])
    if cg_result!=0:
        return cg_result

    # Step 4: conf_wins
    if teamA["conf_wins"] != teamB["conf_wins"]:
        return -1 if teamA["conf_wins"]>teamB["conf_wins"] else 1

    # Step 5: SoV
    if teamA["sov"] != teamB["sov"]:
        return -1 if teamA["sov"]>teamB["sov"] else 1

    # Step 6: fallback alphabetical
    if teamA["team"]<teamB["team"]:
        return -1
    if teamA["team"]>teamB["team"]:
        return 1
    return 0


# =========================
#   TWO-PASS STANDINGS
# =========================

def calculate_standings_two_pass(cutoff_week, schedule_df):
    """
    1) Pass 1: Tally wins/losses/ties, plus div_wins & conf_wins
       (But do NOT fill SoV yet.)
    2) Pass 2: For each team that WON a game vs Opponent X,
       add Opponent X's final record to the winner's SoV aggregator.
       Then SoV = total_opp_wins / total_opp_games.
    """

    relevant = schedule_df[
        (schedule_df["week"] <= cutoff_week) &
        (schedule_df["game_type"] == "REG")
    ].copy()

    all_teams = (
        set(relevant["home_team"]) |
        set(relevant["away_team"]) |
        set(team_divisions.keys())
    )

    # ------------------
    # Pass 1: Tally
    # ------------------
    # We'll store partial info in a dict
    standings_dict = {
        team: {
            "wins": 0, "losses": 0, "ties": 0,
            "div_wins": 0, "conf_wins": 0,
            # We'll fill SoV in pass 2, so for now just placeholders:
            "sov_opp_wins": 0.0,   # sum of (opponent's wins, possibly +0.5 * ties if you prefer)
            "sov_opp_games": 0.0, # sum of (opponent's total games)
        }
        for team in all_teams
    }

    # We also track which opponents each team beat, so we can do pass-2 SoV
    # E.g. beaten_opponents["TEAM"] = set([...]) of who they defeated
    beaten_opponents = {team: set() for team in all_teams}

    for _, game in relevant.iterrows():
        ht = game["home_team"]
        at = game["away_team"]
        hs = game["home_score"]
        aw = game["away_score"]

        if pd.isna(hs) or pd.isna(aw):
            continue

        # Who won or tied?
        if hs > aw:
            # home wins
            standings_dict[ht]["wins"] += 1
            standings_dict[at]["losses"] += 1

            # record that HT beat AT
            beaten_opponents[ht].add(at)

            # div_wins
            if at in divisions.get(team_divisions.get(ht, ""), []):
                standings_dict[ht]["div_wins"] += 1
            # conf_wins
            if team_divisions.get(ht, "").split()[0] == team_divisions.get(at, "").split()[0]:
                standings_dict[ht]["conf_wins"] += 1

        elif aw > hs:
            # away wins
            standings_dict[at]["wins"] += 1
            standings_dict[ht]["losses"] += 1

            # record that AT beat HT
            beaten_opponents[at].add(ht)

            # div_wins
            if ht in divisions.get(team_divisions.get(at, ""), []):
                standings_dict[at]["div_wins"] += 1
            # conf_wins
            if team_divisions.get(ht, "").split()[0] == team_divisions.get(at, "").split()[0]:
                standings_dict[at]["conf_wins"] += 1

        else:
            # tie
            standings_dict[ht]["ties"] += 1
            standings_dict[at]["ties"] += 1

    # Convert to a DataFrame so we can get final W/L/T
    df = pd.DataFrame.from_dict(standings_dict, orient="index").reset_index()
    df.rename(columns={"index": "team"}, inplace=True)

    # Basic win_pct with half-win logic for ties
    df["win_pct"] = (
        (df["wins"] + 0.5 * df["ties"]) /
        (df["wins"] + df["losses"] + df["ties"])
    ).fillna(0)

    # -------------------
    # Pass 2: SoV
    # -------------------
    # Now that we know each team's final record, let's look up for each "TEAM" 
    # which opponents they beat, and how many wins/games those opponents had.
    # Then SoV = sum_of_opponent_wins / sum_of_opponent_games.

    # Let's create a quick dictionary so that we can do O(1) lookups:
    # For each T, total_wins = T's final # of wins, total_games = W + L + T
    wins_lookup = {}
    games_lookup = {}
    for _, row in df.iterrows():
        t = row["team"]
        w_ = row["wins"]
        l_ = row["losses"]
        ti_ = row["ties"]
        wins_lookup[t] = float(w_)  # or (w_ + 0.5*ti_) if you prefer "wins + half ties"
        games_lookup[t] = float(w_ + l_ + ti_)

    # Now, for each TEAM, add up the opponents' final record
    # then compute ratio => SoV
    df["sov"] = 0.0  # will fill now

    # For direct indexing, let's set up a map from team-> row index
    team_idx_map = {row["team"]: i for i, row in df.iterrows()}

    for team in beaten_opponents:
        row_idx = team_idx_map[team]
        opp_wins_sum = 0.0
        opp_games_sum = 0.0

        # For each opponent that "team" beat:
        for opp in beaten_opponents[team]:
            opp_wins_sum += wins_lookup.get(opp, 0.0)
            opp_games_sum += games_lookup.get(opp, 0.0)

        if opp_games_sum > 0:
            df.at[row_idx, "sov"] = opp_wins_sum / opp_games_sum
        else:
            df.at[row_idx, "sov"] = 0.0

    # Recompute final "win_pct" if needed (unchanged)
    df["win_pct"] = (
        (df["wins"] + 0.5 * df["ties"]) /
        (df["wins"] + df["losses"] + df["ties"])
    ).fillna(0)

    return df


# =========================
#   CUSTOM SEEDING 
# =========================

def custom_assign_seeds_for_conference(df, conference_name, schedule_df, seed_col, year):
    """
    1) Identify division winners => seeds #1-4
    2) Next best => seeds #5 up to max_seeds (6 if year<2020, else 7)
    Sort with our custom comparator that uses head-to-head => common-games => conf => SoV
    """
    import functools

    # Decide how many total seeds (per conference) for this year
    max_seeds = 6 if year < 2020 else 7

    conf_divs = {k:v for k,v in divisions.items() if conference_name in k}
    conf_teams = []
    for _, tlist in conf_divs.items():
        conf_teams.extend(tlist)
    conf_teams = set(conf_teams)

    df[seed_col] = pd.NA
    cdf = df[df["team"].isin(conf_teams)].copy()

    # 1) division winners => seeds #1-4
    division_winners = []
    for div_name, tlist in conf_divs.items():
        sub = cdf[cdf["team"].isin(tlist)].copy()
        if sub.empty:
            continue
        slist = sub.to_dict(orient="records")
        slist.sort(key=functools.cmp_to_key(lambda A,B: compare_teams(A,B, schedule_df)))
        division_winners.append(slist[0])  # top

    # sort among themselves
    division_winners.sort(key=functools.cmp_to_key(lambda A,B: compare_teams(A,B,schedule_df)))
    seed_count = 1
    for row in division_winners:
        if seed_count > 4:
            break
        df.loc[df["team"]==row["team"], seed_col] = seed_count
        seed_count += 1

    # 2) wild cards => seeds #5 up to max_seeds
    still_null = df[df[seed_col].isna() & df["team"].isin(conf_teams)].copy()
    stlist = still_null.to_dict(orient="records")
    stlist.sort(key=functools.cmp_to_key(lambda A,B: compare_teams(A,B,schedule_df)))

    while seed_count <= max_seeds and len(stlist) > 0:
        row = stlist.pop(0)
        df.loc[df["team"]==row["team"], seed_col] = seed_count
        seed_count += 1

    return df


def custom_assign_all_seeds(df, schedule_df, year):
    """Assign seeds for both AFC and NFC. 6 seeds if year<2020, else 7 seeds."""
    if "afc_seed" not in df.columns:
        df["afc_seed"] = pd.NA
    if "nfc_seed" not in df.columns:
        df["nfc_seed"] = pd.NA

    df = custom_assign_seeds_for_conference(df, "AFC", schedule_df, "afc_seed", year)
    df = custom_assign_seeds_for_conference(df, "NFC", schedule_df, "nfc_seed", year)
    return df


# =========================
# SIMULATE FINAL WEEK 
# =========================

def simulate_one_outcome(schedule_df, cutoff_week, game_idx, outcome, year):
    """
    Re-run the entire advanced tie-break process
    after forcing one game's result (home_win, away_win, tie).
    """
    cpy = schedule_df.copy()
    if game_idx not in cpy.index:
        return None

    ht = cpy.loc[game_idx,"home_team"]
    at = cpy.loc[game_idx,"away_team"]

    if outcome=="home_win":
        cpy.loc[game_idx,"home_score"] = 21
        cpy.loc[game_idx,"away_score"] = 20
    elif outcome=="away_win":
        cpy.loc[game_idx,"home_score"] = 20
        cpy.loc[game_idx,"away_score"] = 21
    elif outcome=="tie":
        cpy.loc[game_idx,"home_score"] = 20
        cpy.loc[game_idx,"away_score"] = 20
    else:
        return None

    # Recompute full two-pass standings
    st = calculate_standings_two_pass(cutoff_week, cpy)
    st["after_week"] = cutoff_week

    # Now re-assign seeds (with advanced tiebreak) for this scenario
    st = custom_assign_all_seeds(st, cpy, year)
    return st


def process_conference_standings(conf_name, base_standings, schedule_df, cutoff_week, year):
    """
    For each final-week game, we re-run the advanced tie-break simulation
    (simulate_one_outcome) to see if seeds changed for that conference's teams.
    """
    seed_col = "afc_seed" if conf_name == "AFC" else "nfc_seed"

    snap = base_standings[base_standings["after_week"]==cutoff_week].copy()
    snap.set_index("team", inplace=True)
    conf_teams = snap.index[snap[seed_col].notna()]

    final_games = schedule_df[
        (schedule_df["week"]==cutoff_week)&(schedule_df["game_type"]=="REG")
    ]

    results = {}
    for gidx, row in final_games.iterrows():
        ht, at = row["home_team"], row["away_team"]
        # If neither team is in the snapshot, skip
        if (ht not in snap.index) and (at not in snap.index):
            continue

        # Original seeds for those teams
        original = {}
        if ht in conf_teams:
            original[ht] = snap.loc[ht, seed_col]
        if at in conf_teams:
            original[at] = snap.loc[at, seed_col]

        home_changed = False
        away_changed = False

        for outc in ["home_win","away_win","tie"]:
            new_st = simulate_one_outcome(schedule_df, cutoff_week, gidx, outc, year)
            if new_st is None:
                continue
            new_st.set_index("team", inplace=True)

            # Compare seeds
            if ht in conf_teams:
                old_s = original.get(ht, pd.NA)
                new_s = new_st.loc[ht, seed_col]
                if seeds_different(old_s, new_s):
                    home_changed = True

            if at in conf_teams:
                old_s = original.get(at, pd.NA)
                new_s = new_st.loc[at, seed_col]
                if seeds_different(old_s, new_s):
                    away_changed = True

            if home_changed and away_changed:
                break

        if ht in conf_teams:
            results[ht] = "Y" if home_changed else "N"
        if at in conf_teams:
            results[at] = "Y" if away_changed else "N"

    df = pd.DataFrame.from_dict(results, orient="index", columns=["seeding_impact"]).reset_index()
    df.rename(columns={"index":"team"}, inplace=True)
    df["conference"] = conf_name
    return df


# =========================
#         MAIN
# =========================

if __name__=="__main__":
    for year in years:
        print(f"Processing year {year}...")

        # 1) Load data
        games = nfl.import_schedules([year])
        games.replace({"home_team":team_mapping, "away_team":team_mapping}, inplace=True)
        # only REG
        games = games[games["game_type"]=="REG"].copy()
        games.set_index(games.index, inplace=True)

        # 2) Two-pass standings for Wk17 and Wk18
        st17 = calculate_standings_two_pass(17, games)
        st17["after_week"] = 17
        st18 = calculate_standings_two_pass(18, games)
        st18["after_week"] = 18

        combined = pd.concat([st17, st18], ignore_index=True)

        # 3) Assign seeds, up to 6 if year<2020, else 7, using advanced tie-break
        final_out = []
        for aw in [17, 18]:
            sub = combined[combined["after_week"]==aw].copy()
            sub = custom_assign_all_seeds(sub, games, year)
            final_out.append(sub)

        final_standings_for_year = pd.concat(final_out, ignore_index=True)

            # Right AFTER you've produced `final_standings_for_year` and have the `games` DataFrame:
# e.g. right after the line:
#   final_standings_for_year = pd.concat(final_out, ignore_index=True)

        print("\n=== DEBUG #1: PHI after Week 17 ===")
        phi_w17 = final_standings_for_year[
            (final_standings_for_year["team"] == "PHI") &
            (final_standings_for_year["after_week"] == 17)
        ]
        print(phi_w17.to_string(index=False))

        print("\n=== DEBUG #2: DAL after Week 17 ===")
        dal_w17 = final_standings_for_year[
            (final_standings_for_year["team"] == "DAL") &
            (final_standings_for_year["after_week"] == 17)
        ]
        print(dal_w17.to_string(index=False))

        print("\n=== DEBUG #3: PHI after Week 18 ===")
        phi_w18 = final_standings_for_year[
            (final_standings_for_year["team"] == "PHI") &
            (final_standings_for_year["after_week"] == 18)
        ]
        print(phi_w18.to_string(index=False))

        print("\n=== DEBUG #4: DAL after Week 18 ===")
        dal_w18 = final_standings_for_year[
            (final_standings_for_year["team"] == "DAL") &
            (final_standings_for_year["after_week"] == 18)
        ]
        print(dal_w18.to_string(index=False))

        # Now let's check final-week schedule (Week 18)
        print("\n=== DEBUG #5: WEEK 18 GAMES ===")
        week18_games = games[
            (games["week"] == 18) &
            (games["game_type"] == "REG")
        ]
        print(week18_games[[
            "home_team","away_team","home_score","away_score","week","game_type"
        ]].to_string(index=False))

        # Filter specifically for PHI's final game if it exists
        print("\n=== DEBUG #6: PHI's Week 18 game, if any ===")
        phi_final = week18_games[
            (week18_games["home_team"] == "PHI") |
            (week18_games["away_team"] == "PHI")
        ]
        print(phi_final.to_string(index=False))

        print("\n--- DONE DEBUGGING PHI vs DAL SCENARIO ---")


        # 4) Debug print
        cut = 18 if year>=2021 else 17
        print(f"\n--- DEBUG: STANDINGS AFTER WEEK {cut}, YEAR {year} ---")
        cutdf = final_standings_for_year[final_standings_for_year["after_week"]==cut].copy()
        # Just sort by seeds to see final
        cutdf.sort_values(["afc_seed","nfc_seed","win_pct"], inplace=True, na_position="last")
        print(cutdf[["team","wins","losses","ties","win_pct","conf_wins","sov","afc_seed","nfc_seed"]].to_string(index=False))

        # 5) seeding impact
        afc_i = process_conference_standings("AFC", final_standings_for_year, games, cut, year)
        nfc_i = process_conference_standings("NFC", final_standings_for_year, games, cut, year)
        combined_i = pd.concat([afc_i, nfc_i], ignore_index=True)

        out_file = f"week_{cut}_seeding_impact_{year}.csv"
        combined_i.to_csv(out_file, index=False)
        print(f"Finished {year}. Output: {out_file}")
