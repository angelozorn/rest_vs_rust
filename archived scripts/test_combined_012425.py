import nfl_data_py as nfl
import pandas as pd
import numpy as np
import functools
import itertools

# =========================
#        SHARED DATA
# =========================

years = range(2023, 2024)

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
    # same as before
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
                a_wins += 1
            else:
                b_wins += 1
        elif as_ > hs:
            if at == A:
                a_wins += 1
            else:
                b_wins += 1
    return (a_wins > b_wins)

def compare_common_games(schedule_df, A, B):
    # same as before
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
        return 0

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
    Extended 2-team comparator with advanced tie-break:
      1) Win pct
      2) Head-to-head
      3) Common games
      4) Conf wins
      5) SoV
      6) Alphabetical
    """
    diff = teamB["win_pct"] - teamA["win_pct"]
    if abs(diff)>1e-9:
        return -1 if diff<0 else 1

    if did_teamA_beat_teamB(schedule_df, teamA["team"], teamB["team"]):
        return -1
    if did_teamA_beat_teamB(schedule_df, teamB["team"], teamA["team"]):
        return 1

    cg_result = compare_common_games(schedule_df, teamA["team"], teamB["team"])
    if cg_result!=0:
        return cg_result

    if teamA["conf_wins"] != teamB["conf_wins"]:
        return -1 if teamA["conf_wins"]>teamB["conf_wins"] else 1

    if teamA["sov"] != teamB["sov"]:
        return -1 if teamA["sov"]>teamB["sov"] else 1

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
    1) Tally wins/losses/ties + div_wins/conf_wins
    2) SoV => sum_of_opponent_wins / sum_of_opponent_games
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

    standings_dict = {
        tm: {"wins":0,"losses":0,"ties":0,"div_wins":0,"conf_wins":0}
        for tm in all_teams
    }
    beaten_opponents = {tm:set() for tm in all_teams}

    for _, game in relevant.iterrows():
        ht, at = game["home_team"], game["away_team"]
        hs, as_ = game["home_score"], game["away_score"]
        if pd.isna(hs) or pd.isna(as_):
            continue
        if hs>as_:
            standings_dict[ht]["wins"]+=1
            standings_dict[at]["losses"]+=1
            beaten_opponents[ht].add(at)

            # div/conference
            if at in divisions.get(team_divisions.get(ht,""),[]):
                standings_dict[ht]["div_wins"]+=1
            if team_divisions.get(ht,"").split()[0]==team_divisions.get(at,"").split()[0]:
                standings_dict[ht]["conf_wins"]+=1

        elif as_>hs:
            standings_dict[at]["wins"]+=1
            standings_dict[ht]["losses"]+=1
            beaten_opponents[at].add(ht)

            if ht in divisions.get(team_divisions.get(at,""),[]):
                standings_dict[at]["div_wins"]+=1
            if team_divisions.get(ht,"").split()[0]==team_divisions.get(at,"").split()[0]:
                standings_dict[at]["conf_wins"]+=1
        else:
            standings_dict[ht]["ties"]+=1
            standings_dict[at]["ties"]+=1

    df = pd.DataFrame.from_dict(standings_dict, orient="index").reset_index()
    df.rename(columns={"index":"team"}, inplace=True)
    df["win_pct"] = (
        (df["wins"] + 0.5*df["ties"])/
        (df["wins"]+df["losses"]+df["ties"])
    ).fillna(0)

    # pass 2 => SoV
    wins_lu = {}
    games_lu= {}
    for _, row in df.iterrows():
        t = row["team"]
        w_ = row["wins"]
        l_ = row["losses"]
        ti_ = row["ties"]
        wins_lu[t] = float(w_)
        games_lu[t]= float(w_ + l_ + ti_)

    df["sov"] = 0.0
    idx_map = {row["team"]:i for i,row in df.iterrows()}

    for t, opps in beaten_opponents.items():
        row_idx = idx_map[t]
        opp_wins_sum=0.0
        opp_games_sum=0.0
        for op in opps:
            opp_wins_sum += wins_lu.get(op,0.0)
            opp_games_sum += games_lu.get(op,0.0)
        if opp_games_sum>0:
            df.at[row_idx, "sov"] = opp_wins_sum/opp_games_sum
        else:
            df.at[row_idx, "sov"] = 0.0

    df["win_pct"] = (
        (df["wins"]+0.5*df["ties"])/
        (df["wins"]+df["losses"]+df["ties"])
    ).fillna(0)

    return df

# =========================
#  SEED-ASSIGNMENT
# =========================

def custom_assign_seeds_for_conference(df, conference_name, schedule_df, seed_col, year):
    max_seeds = 6 if year<2020 else 7

    conf_divs = {k:v for k,v in divisions.items() if conference_name in k}
    conf_teams=[]
    for _,lst in conf_divs.items():
        conf_teams.extend(lst)
    conf_teams = set(conf_teams)

    df[seed_col] = pd.NA
    cdf = df[df["team"].isin(conf_teams)].copy()

    # 1) Division winners => seeds #1..4
    division_winners=[]
    for _, tlist in conf_divs.items():
        sub = cdf[cdf["team"].isin(tlist)].copy()
        if sub.empty:
            continue
        slist = sub.to_dict(orient="records")
        slist.sort(key=functools.cmp_to_key(lambda A,B: compare_teams(A,B,schedule_df)))
        division_winners.append(slist[0])

    division_winners.sort(key=functools.cmp_to_key(lambda A,B: compare_teams(A,B,schedule_df)))
    seed_count=1
    for row in division_winners:
        if seed_count>4:
            break
        df.loc[df["team"]==row["team"], seed_col] = seed_count
        seed_count+=1

    # 2) Wild-cards => seeds #5..max_seeds
    still_null = df[df[seed_col].isna() & df["team"].isin(conf_teams)].copy()
    stlist=still_null.to_dict(orient="records")
    stlist.sort(key=functools.cmp_to_key(lambda A,B: compare_teams(A,B,schedule_df)))
    while seed_count<=max_seeds and len(stlist)>0:
        row = stlist.pop(0)
        df.loc[df["team"]==row["team"], seed_col] = seed_count
        seed_count+=1

    return df

def custom_assign_all_seeds(df, schedule_df, year):
    if "afc_seed" not in df.columns:
        df["afc_seed"]=pd.NA
    if "nfc_seed" not in df.columns:
        df["nfc_seed"]=pd.NA

    df = custom_assign_seeds_for_conference(df,"AFC",schedule_df,"afc_seed",year)
    df = custom_assign_seeds_for_conference(df,"NFC",schedule_df,"nfc_seed",year)
    return df


# =========================
#  MULTI-OUTCOME SCENARIOS
# =========================

def simulate_one_outcome(schedule_df, cutoff_week, game_idx, outcome, year):
    cpy = schedule_df.copy()
    if game_idx not in cpy.index:
        return None
    ht = cpy.loc[game_idx,"home_team"]
    at = cpy.loc[game_idx,"away_team"]

    if outcome=="home_win":
        cpy.loc[game_idx,"home_score"]=21
        cpy.loc[game_idx,"away_score"]=20
    elif outcome=="away_win":
        cpy.loc[game_idx,"home_score"]=20
        cpy.loc[game_idx,"away_score"]=21
    elif outcome=="tie":
        cpy.loc[game_idx,"home_score"]=20
        cpy.loc[game_idx,"away_score"]=20
    else:
        return None

    st= calculate_standings_two_pass(cutoff_week,cpy)
    st["after_week"]=cutoff_week
    st= custom_assign_all_seeds(st, cpy, year)
    return st

def simulate_multi_outcomes(schedule_df, cutoff_week, outcomes_dict, year):
    cpy = schedule_df.copy()
    for g_idx,outc in outcomes_dict.items():
        if g_idx not in cpy.index:
            continue
        ht = cpy.loc[g_idx,"home_team"]
        at = cpy.loc[g_idx,"away_team"]
        if outc=="home_win":
            cpy.loc[g_idx,"home_score"]=21
            cpy.loc[g_idx,"away_score"]=20
        elif outc=="away_win":
            cpy.loc[g_idx,"home_score"]=20
            cpy.loc[g_idx,"away_score"]=21
        elif outc=="tie":
            cpy.loc[g_idx,"home_score"]=20
            cpy.loc[g_idx,"away_score"]=20

    st= calculate_standings_two_pass(cutoff_week, cpy)
    st["after_week"]=cutoff_week
    st= custom_assign_all_seeds(st, cpy, year)
    return st


# Identify in-contention teams, relevant final-week games, etc.
def get_in_contention_teams(base_standings, cutoff_week, conference_name, year):
    seed_col = "afc_seed" if conference_name=="AFC" else "nfc_seed"

    snap = base_standings[base_standings["after_week"]==cutoff_week].copy()
    snap= snap[~snap[seed_col].isna()].copy()
    if snap.empty:
        return set()

    max_seeds=6 if year<2020 else 7

    div_leaders= snap[snap[seed_col]<=4].copy()
    last_wc   = snap[snap[seed_col]==max_seeds].copy()

    div_leaders["net"] = div_leaders["wins"] +0.5*div_leaders["ties"]
    last_wc["net"]     = last_wc["wins"]    +0.5*last_wc["ties"]

    leader_nets = div_leaders["net"].tolist()
    wc_nets     = last_wc["net"].tolist()

    target_nets= leader_nets + wc_nets

    snap["team_net"]= snap["wins"]+ 0.5*snap["ties"]

    in_cont= set()
    for i,row in snap.iterrows():
        tm= row["team"]
        tnet= row["team_net"]
        for tv in target_nets:
            if abs(tnet-tv)<=1.0:
                in_cont.add(tm)
                break
    return in_cont

def get_relevant_games(schedule_df, cutoff_week, contending_teams):
    final_games = schedule_df[
        (schedule_df["week"]==cutoff_week)&
        (schedule_df["game_type"]=="REG")
    ].copy()
    return final_games[
        final_games["home_team"].isin(contending_teams)|
        final_games["away_team"].isin(contending_teams)
    ]

def process_conference_standings_multi_limited(conference_name, base_standings, schedule_df, cutoff_week, year):
    """
    Enumerate *all possible outcomes* for relevant final-week games in this conference,
    merges multi-scenario changes into one 'seeding_impact' column.
    """
    seed_col = "afc_seed" if conference_name=="AFC" else "nfc_seed"

    snap = base_standings[base_standings["after_week"]==cutoff_week].copy()
    snap.set_index("team", inplace=True)

    original_seeds= snap[seed_col].to_dict()
    conf_teams= [t for t in original_seeds if not pd.isna(original_seeds[t])]

    in_cont = get_in_contention_teams(base_standings, cutoff_week, conference_name, year)
    relevant = get_relevant_games(schedule_df, cutoff_week, in_cont)
    if relevant.empty:
        # no relevant => all conf_teams => 'N'
        out=[]
        for t in conf_teams:
            out.append({"team":t,"seeding_impact":"N","conference":conference_name})
        return pd.DataFrame(out)

    game_indices= list(relevant.index)
    outcomes= ["home_win","away_win","tie"]

    seed_changed= {t:False for t in conf_teams}

    from itertools import product
    all_combos= product(outcomes, repeat=len(game_indices))

    for combo in all_combos:
        out_dict= {}
        for g_idx,outc in zip(game_indices,combo):
            out_dict[g_idx]= outc

        new_st= simulate_multi_outcomes(schedule_df, cutoff_week, out_dict, year)
        new_st.set_index("team", inplace=True)

        for t in conf_teams:
            old_s= original_seeds.get(t, pd.NA)
            new_s= new_st.loc[t, seed_col] if t in new_st.index else pd.NA
            if seeds_different(old_s, new_s):
                seed_changed[t]= True

    rows=[]
    for t in conf_teams:
        rows.append({
            "team":t,
            "seeding_impact":"Y" if seed_changed[t] else "N",
            "conference": conference_name
        })
    return pd.DataFrame(rows)

# =========================
#         MAIN
# =========================

if __name__=="__main__":

    for year in years:
        print(f"Processing year {year}...")

        # 1) Load the schedule data
        games = nfl.import_schedules([year])
        games.replace({"home_team":team_mapping, "away_team":team_mapping}, inplace=True)
        games = games[games["game_type"]=="REG"].copy()
        games.set_index(games.index, inplace=True)

        # 2) Produce standings for Wk 17 & Wk 18, then seed them
        st17 = calculate_standings_two_pass(17, games)
        st17["after_week"] = 17
        st17_seeds = custom_assign_all_seeds(st17.copy(), games, year)

        st18 = calculate_standings_two_pass(18, games)
        st18["after_week"] = 18
        st18_seeds = custom_assign_all_seeds(st18.copy(), games, year)

        final_standings_for_year = pd.concat([st17_seeds, st18_seeds], ignore_index=True)

        # 3) Now run multi-outcome logic for the final cutoff => Wk17 if year<2021 else Wk18
        cutoff = 18 if year>=2021 else 17
        afc_multi = process_conference_standings_multi_limited("AFC", final_standings_for_year, games, cutoff, year)
        nfc_multi = process_conference_standings_multi_limited("NFC", final_standings_for_year, games, cutoff, year)
        combined_multi = pd.concat([afc_multi, nfc_multi], ignore_index=True)
        # combined_multi: columns => ["team","seeding_impact","conference"]

        # 4) We'll merge that multi-outcome Y/N onto the final standings
        #    but we only want the final cutoff's rows (the final "week 17 or 18" snapshot).
        #    We'll name the merged file => playoff_standings_{year}.csv
        final_cutoff_df = final_standings_for_year[final_standings_for_year["after_week"]==cutoff].copy()

        # Merge on "team"
        merged_df = pd.merge(
            final_cutoff_df,
            combined_multi[["team","seeding_impact"]],  # no need for "conference"
            on="team",
            how="left"
        )
        # If some teams didn't appear in combined_multi (like out-of-conference or no seed?), seeding_impact might be NaN
        # We can fill them with "N"
        merged_df["seeding_impact"] = merged_df["seeding_impact"].fillna("N")

        # 5) Sort them for clarity => first by afc_seed, then nfc_seed, then name or something
        merged_df.sort_values(
            by=["afc_seed","nfc_seed","win_pct"],
            ascending=[True, True, False],
            inplace=True,
            na_position="last"
        )

        # 6) Save to a single CSV => playoff_standings_{year}.csv
        out_file = f"playoff_standings_{year}.csv"
        merged_df.to_csv(out_file, index=False)

        print(f"Finished processing {year}. Created {out_file} with final standings + seeding_impact.")
