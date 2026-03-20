import nfl_data_py as nfl
import pandas as pd
import numpy as np
import functools
import itertools
import requests
from bs4 import BeautifulSoup
from team_mapping import team_mapping as full_name_to_abbrev

# =========================
#        SHARED DATA
# =========================

# We'll process 2002..2003 for demonstration
years = range(2023, 2024)

team_mapping = {
    "STL": "LAR", "SD": "LAC", "OAK": "LV", "HST": "HOU",
    "CLV": "CLE", "BLT": "BAL", "LA":  "LAR",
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
    t: div_name
    for div_name, tlist in divisions.items()
    for t in tlist
}


# =========================
#     HELPER FUNCTIONS
# =========================

def seeds_different(old_val, new_val):
    """Return True if two seed values differ (including NA vs non-NA)."""
    if pd.isna(old_val) and pd.isna(new_val):
        return False
    if pd.isna(old_val) != pd.isna(new_val):
        return True
    return (old_val != new_val)

def did_teamA_beat_teamB(schedule_df, A, B):
    """Return True if A had more H2H wins than B. Ignores ties & partial data."""
    h2h = schedule_df[
        ((schedule_df["home_team"] == A) & (schedule_df["away_team"] == B)) |
        ((schedule_df["home_team"] == B) & (schedule_df["away_team"] == A))
    ]
    a_wins, b_wins = 0, 0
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
    """
    Compare 2 teams' records in common games. Return:
      -1 if Team A is better,
      +1 if Team B is better,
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
    a_opps = set(
        g["away_team"] if g["home_team"]==A else g["home_team"]
        for _,g in a_games.iterrows()
    )
    b_opps = set(
        g["away_team"] if g["home_team"]==B else g["home_team"]
        for _,g in b_games.iterrows()
    )
    common_opp = a_opps.intersection(b_opps)
    if len(common_opp) < 4:
        return 0

    def record_in_common(games, T):
        w, l, t = 0, 0, 0
        for _, row in games.iterrows():
            opp = row["away_team"] if row["home_team"]==T else row["home_team"]
            if opp not in common_opp:
                continue
            hs, as_ = row["home_score"], row["away_score"]
            if pd.isna(hs) or pd.isna(as_):
                continue
            if row["home_team"]==T and hs>as_:
                w += 1
            elif row["away_team"]==T and as_>hs:
                w += 1
            elif hs==as_:
                t += 1
            else:
                l += 1
        total = w + l + t
        return (w + 0.5*t) / total if total>0 else 0

    a_cg = record_in_common(a_games, A)
    b_cg = record_in_common(b_games, B)
    if abs(a_cg - b_cg)>1e-9:
        return -1 if a_cg>b_cg else 1
    return 0

def compare_teams(teamA, teamB, schedule_df):
    """
    Compare two dicts "teamA","win_pct","conf_wins","sov" with "teamB", plus the schedule_df.
    Return -1 if A is better, +1 if B is better, 0 if tie.
    """
    diff = teamB["win_pct"] - teamA["win_pct"]
    if abs(diff)>1e-9:
        return -1 if diff<0 else 1

    # Head-to-head
    if did_teamA_beat_teamB(schedule_df, teamA["team"], teamB["team"]):
        return -1
    if did_teamA_beat_teamB(schedule_df, teamB["team"], teamA["team"]):
        return 1

    # Common games
    cg = compare_common_games(schedule_df, teamA["team"], teamB["team"])
    if cg!=0:
        return cg

    # Conf wins
    if teamA["conf_wins"]!=teamB["conf_wins"]:
        return -1 if teamA["conf_wins"]>teamB["conf_wins"] else 1

    # SoV
    if teamA["sov"]!=teamB["sov"]:
        return -1 if teamA["sov"]>teamB["sov"] else 1

    # Alphabetical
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
    1) Tally wins/losses/ties + div/conf wins,
    2) SoV => sum_of_opponent_wins / sum_of_opponent_games
    """
    relevant = schedule_df[
        (schedule_df["week"]<=cutoff_week) &
        (schedule_df["game_type"]=="REG")
    ].copy()

    all_teams = set(relevant["home_team"])|set(relevant["away_team"])|set(team_divisions.keys())
    st_map = {t: dict(wins=0, losses=0, ties=0, div_wins=0, conf_wins=0) for t in all_teams}
    beaten_opps = {t:set() for t in all_teams}

    for _, game in relevant.iterrows():
        ht,at = game["home_team"], game["away_team"]
        hs,as_ = game["home_score"], game["away_score"]
        if pd.isna(hs) or pd.isna(as_):
            continue
        if hs>as_:
            st_map[ht]["wins"] +=1
            st_map[at]["losses"]+=1
            beaten_opps[ht].add(at)
            # div
            if at in divisions.get(team_divisions.get(ht,""),[]):
                st_map[ht]["div_wins"]+=1
            # conf
            if team_divisions.get(ht,"").split()[0] == team_divisions.get(at,"").split()[0]:
                st_map[ht]["conf_wins"]+=1
        elif as_>hs:
            st_map[at]["wins"] +=1
            st_map[ht]["losses"]+=1
            beaten_opps[at].add(ht)
            if ht in divisions.get(team_divisions.get(at,""),[]):
                st_map[at]["div_wins"]+=1
            if team_divisions.get(ht,"").split()[0] == team_divisions.get(at,"").split()[0]:
                st_map[at]["conf_wins"]+=1
        else:
            st_map[ht]["ties"]+=1
            st_map[at]["ties"]+=1

    df = pd.DataFrame.from_dict(st_map, orient="index").reset_index()
    df.rename(columns={"index":"team"}, inplace=True)

    df["win_pct"] = ((df["wins"]+0.5*df["ties"]) / (df["wins"]+df["losses"]+df["ties"])).fillna(0)

    # pass2 => SoV
    wins_lookup = df.set_index("team")["wins"].to_dict()
    games_lookup= df.apply(lambda r: r["wins"]+r["losses"]+r["ties"], axis=1).to_dict()
    # better to do a dict from team-> index
    idx_map = {row["team"]: i for i,row in df.iterrows()}

    df["sov"]=0.0
    for tm, oppset in beaten_opps.items():
        row_idx = idx_map[tm]
        opp_wins_sum, opp_games_sum = 0.0, 0.0
        for opp in oppset:
            opp_wins_sum += wins_lookup.get(opp, 0.0)
            # We might need the total games from a separate structure:
            # or re-derive from df
            opp_games_sum += (df.loc[idx_map[opp],"wins"] + 
                              df.loc[idx_map[opp],"losses"] + 
                              df.loc[idx_map[opp],"ties"])
        if opp_games_sum>0:
            df.at[row_idx,"sov"] = opp_wins_sum/opp_games_sum

    df["win_pct"]= ((df["wins"]+0.5*df["ties"]) / (df["wins"]+df["losses"]+df["ties"])).fillna(0)
    return df


# =========================
#   SEED ASSIGNMENT
# =========================

def custom_assign_seeds_for_conference(df, conf_name, schedule_df, seed_col, year):
    """Given a DataFrame of team stats => compute seeds for AFC or NFC."""
    max_seeds = 6 if year<2020 else 7
    conf_divs = {k:v for k,v in divisions.items() if conf_name in k}
    conf_teams = []
    for _, tlist in conf_divs.items():
        conf_teams.extend(tlist)
    conf_teams = set(conf_teams)

    df[seed_col] = pd.NA
    subset_conf = df[df["team"].isin(conf_teams)].copy()

    # 1) Div winners => seeds #1..4
    div_winners = []
    for _, tlist in conf_divs.items():
        sub = subset_conf[subset_conf["team"].isin(tlist)].copy()
        if sub.empty:
            continue
        sl = sub.to_dict(orient="records")
        sl.sort(key=functools.cmp_to_key(lambda A,B: compare_teams(A,B,schedule_df)))
        div_winners.append(sl[0])
    div_winners.sort(key=functools.cmp_to_key(lambda A,B: compare_teams(A,B,schedule_df)))

    seed_count=1
    for row in div_winners:
        if seed_count>4: break
        df.loc[df["team"]==row["team"], seed_col] = seed_count
        seed_count+=1

    # 2) wildcards => seeds #5..max_seeds
    still_null = df[df[seed_col].isna() & df["team"].isin(conf_teams)].copy()
    stl = still_null.to_dict(orient="records")
    stl.sort(key=functools.cmp_to_key(lambda A,B: compare_teams(A,B,schedule_df)))
    while seed_count<=max_seeds and len(stl)>0:
        row = stl.pop(0)
        df.loc[df["team"]==row["team"], seed_col] = seed_count
        seed_count+=1

    return df

def custom_assign_all_seeds(df, schedule_df, year):
    """Assign both 'afc_seed' and 'nfc_seed' via your custom logic."""
    if "afc_seed" not in df.columns:
        df["afc_seed"] = pd.NA
    if "nfc_seed" not in df.columns:
        df["nfc_seed"] = pd.NA

    df = custom_assign_seeds_for_conference(df, "AFC", schedule_df, "afc_seed", year)
    df = custom_assign_seeds_for_conference(df, "NFC", schedule_df, "nfc_seed", year)
    return df


# =========================
# MULTI-OUTCOME SCENARIOS
# =========================

def simulate_one_outcome(schedule_df, cutoff_week, game_idx, outcome, year):
    cpy = schedule_df.copy()
    if game_idx not in cpy.index:
        return None
    ht,at = cpy.loc[game_idx,"home_team"], cpy.loc[game_idx,"away_team"]

    if outcome=="home_win":
        cpy.loc[game_idx,"home_score"]=21
        cpy.loc[game_idx,"away_score"]=20
    elif outcome=="away_win":
        cpy.loc[game_idx,"home_score"]=20
        cpy.loc[game_idx,"away_score"]=21
    elif outcome=="tie":
        cpy.loc[game_idx,"home_score"]=20
        cpy.loc[game_idx,"away_score"]=20

    st = calculate_standings_two_pass(cutoff_week, cpy)
    st["after_week"] = cutoff_week
    st = custom_assign_all_seeds(st, cpy, year)
    return st

def simulate_multi_outcomes(schedule_df, cutoff_week, out_dict, year):
    """Given a dict{game_idx-> "home_win"/"away_win"/"tie"}, apply them all then recalc standings."""
    cpy = schedule_df.copy()
    for gid,outc in out_dict.items():
        if gid not in cpy.index:
            continue
        if outc=="home_win":
            cpy.loc[gid,"home_score"]=21
            cpy.loc[gid,"away_score"]=20
        elif outc=="away_win":
            cpy.loc[gid,"home_score"]=20
            cpy.loc[gid,"away_score"]=21
        elif outc=="tie":
            cpy.loc[gid,"home_score"]=20
            cpy.loc[gid,"away_score"]=20

    st = calculate_standings_two_pass(cutoff_week, cpy)
    st["after_week"] = cutoff_week
    st = custom_assign_all_seeds(st, cpy, year)
    return st


def get_in_contention_teams(base_standings, cutoff_week, conf_name, year):
    """Return set of conf_name teams that are close to playoff line."""
    seed_col = "afc_seed" if conf_name=="AFC" else "nfc_seed"
    snap = base_standings[ base_standings["after_week"]==cutoff_week ].copy()
    snap = snap[ ~snap[seed_col].isna() ]
    if snap.empty:
        return set()
    max_seeds = 6 if year<2020 else 7
    div_leaders = snap[snap[seed_col]<=4]
    last_wc     = snap[snap[seed_col]==max_seeds]
    if div_leaders.empty and last_wc.empty:
        return set()

    div_leaders["net"] = div_leaders["wins"] + 0.5*div_leaders["ties"]
    last_wc["net"]     = last_wc["wins"]     + 0.5*last_wc["ties"]

    leader_nets = div_leaders["net"].tolist()
    wc_nets     = last_wc["net"].tolist()
    target_nets = leader_nets + wc_nets

    snap["team_net"] = snap["wins"] + 0.5*snap["ties"]

    in_cont = set()
    for i,r in snap.iterrows():
        tm = r["team"]
        t_net = r["team_net"]
        for tv in target_nets:
            if abs(t_net - tv)<=1.0:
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

def process_conference_standings_multi_limited(conf_name, base_standings, schedule_df, cutoff_week, year):
    """
    Try all outcomes for relevant final-week games among in-contention teams in conf_name,
    see if seeds change. Mark 'seeding_impact' as Y if so, else N.
    """
    seed_col = "afc_seed" if conf_name=="AFC" else "nfc_seed"

    snap = base_standings[ base_standings["after_week"]==cutoff_week ].copy()
    snap.set_index("team", inplace=True)
    original = snap[seed_col].to_dict()
    conf_teams = [t for t in original if pd.notna(original[t])]

    in_cont = get_in_contention_teams(base_standings, cutoff_week, conf_name, year)
    relevant = get_relevant_games(schedule_df, cutoff_week, in_cont)
    if relevant.empty:
        # Then none of these conf_teams can change seeds
        return pd.DataFrame([dict(team=t, seeding_impact="N", conference=conf_name) for t in conf_teams])

    from itertools import product
    all_outcomes = ["home_win","away_win","tie"]
    combos = product(all_outcomes, repeat=len(relevant.index))
    game_idx_list = list(relevant.index)

    seed_changed = {t:False for t in conf_teams}
    for c in combos:
        d = {}
        for g_idx, outc in zip(game_idx_list, c):
            d[g_idx] = outc
        new_st = simulate_multi_outcomes(schedule_df, cutoff_week, d, year)
        new_st.set_index("team", inplace=True)
        for t in conf_teams:
            old_sd = original.get(t, pd.NA)
            new_sd = new_st.loc[t, seed_col] if t in new_st.index else pd.NA
            if seeds_different(old_sd, new_sd):
                seed_changed[t] = True

    rows = []
    for t in conf_teams:
        rows.append(dict(team=t,
                         seeding_impact="Y" if seed_changed[t] else "N",
                         conference=conf_name))
    return pd.DataFrame(rows)


# =========================
#   SCRAPE & MERGE
# =========================

base_url = "https://www.nfl.com/standings/conference/{}/REG"

def scrape_playoff_teams(year):
    """
    Scrape official NFL RANK from the standings page. Return DataFrame columns:
      [Conference, Year, team, W, L, T, RANK, ...]
    """
    url = base_url.format(year)
    headers = { "User-Agent":"Mozilla/5.0 ..." }

    resp = requests.get(url, headers=headers)
    if resp.status_code!=200:
        print(f"Failed to retrieve {url}, code={resp.status_code}")
        return None

    soup = BeautifulSoup(resp.text,"html.parser")
    tbls = soup.find_all('div', class_='d3-o-table--horizontal-scroll')
    if not tbls:
        print(f"No standings tables found for {year}")
        return None

    playoff_teams_per_conf = 6 if year<2020 else 7
    all_columns = []
    records = []
    conf_list = ["AFC","NFC"]
    for conf, table in zip(conf_list, tbls):
        rows = table.find('tbody').find_all('tr')
        if not all_columns:
            header_row = table.find('thead').find_all('th')
            all_columns = ["Conference","Year"] + [th.text.strip() for th in header_row]

        for tr in rows:
            tds = tr.find_all('td')
            if len(tds)< len(all_columns)-2:
                continue
            raw_team = tds[0].text.strip()
            clean_team = raw_team.split("\n")[0].strip()
            cell_vals = [clean_team] + [td.text.strip() for td in tds[1:]]

            cell_vals = [conf,year] + cell_vals
            # RANK is presumably index=4 after we add conf+year
            rank_str = tds[4].text.strip()
            try:
                rank = int(rank_str)
            except:
                continue
            if rank>playoff_teams_per_conf:
                continue

            d = dict(zip(all_columns, cell_vals))
            records.append(d)

    if not records:
        return None
    df = pd.DataFrame(records)

    # unify to "team"
    if "AFC Team" in df.columns:
        df.rename(columns={"AFC Team": "team"}, inplace=True)
    elif "NFC Team" in df.columns:
        df.rename(columns={"NFC Team": "team"}, inplace=True)

    # map to abbreviations
    if "team" in df.columns:
        df["team"] = df["team"].map(full_name_to_abbrev)

    return df

def merge_outputs_for_year(years,
                           adv_prefix="playoff_standings",
                           scrape_prefix="scraped_columns",
                           out_prefix="playoff_standings_final"):
    """
    For each year:
      - read local advanced seeds => e.g. "playoff_standings_{year}.csv" 
      - read scraped official => e.g. "scraped_columns_{year}.csv" with columns 'Conference','RANK'
      - merge => override local seeds with official rank if present
      - write => "playoff_standings_final_{year}.csv"
    """
    for year in years:
        adv_file   = f"{adv_prefix}_{year}.csv"
        scrape_file= f"{scrape_prefix}_{year}.csv"
        out_file   = f"{out_prefix}_{year}.csv"

        adv_df = pd.read_csv(adv_file)
        scp_df = pd.read_csv(scrape_file)  # must contain 'Conference','RANK','team'

        # Merge on 'team'
        merged = pd.merge(adv_df, scp_df, how="left", on="team")

        # Overwrite seeds with official RANK if not NaN
        def override_seeds(row):
            # if row["RANK"] is not NaN => official rank
            # if row["Conference"]=="AFC", set row["afc_seed"] = row["RANK"]
            # if row["Conference"]=="NFC", set row["nfc_seed"] = row["RANK"]
            # else do nothing
            aseed  = row["afc_seed"]
            nseed  = row["nfc_seed"]
            if pd.notna(row.get("RANK",np.nan)):
                if row.get("Conference","")=="AFC":
                    aseed = row["RANK"]
                elif row.get("Conference","")=="NFC":
                    nseed = row["RANK"]
            return aseed, nseed

        # apply row by row
        merged["afc_seed"], merged["nfc_seed"] = zip(
            *merged.apply(override_seeds, axis=1)
        )

        # Convert seeds to numeric for sorting
        merged["afc_seed"] = pd.to_numeric(merged["afc_seed"], errors="coerce")
        merged["nfc_seed"] = pd.to_numeric(merged["nfc_seed"], errors="coerce")

        # optionally re-sort
        merged.sort_values(
            by=["afc_seed","nfc_seed","win_pct"],
            ascending=[True, True, False],
            inplace=True,
            na_position="last"
        )

        merged.to_csv(out_file, index=False)
        print(f"Merged => {out_file} (overriding seeds with official RANK)")

# =========================
#       MAIN SCRIPT
# =========================

if __name__=="__main__":
    # A) Produce local seeds => "playoff_standings_{year}.csv"
    for year in years:
        print(f"Processing year {year}...")

        # 1) Schedules
        games = nfl.import_schedules([year])
        games.replace({"home_team":team_mapping,"away_team":team_mapping}, inplace=True)
        games = games[games["game_type"]=="REG"].copy()
        games.set_index(games.index, inplace=True)

        # 2) Two-pass => seeds => for Wk17 & Wk18
        st17 = calculate_standings_two_pass(17, games)
        st17["after_week"] = 17
        st17_seeds = custom_assign_all_seeds(st17.copy(), games, year)

        st18 = calculate_standings_two_pass(18, games)
        st18["after_week"] = 18
        st18_seeds = custom_assign_all_seeds(st18.copy(), games, year)

        final_standings_for_year = pd.concat([st17_seeds, st18_seeds], ignore_index=True)

        # 3) multi-outcome => "seeding_impact"
        cutoff = 18 if year>=2021 else 17
        afc_i = process_conference_standings_multi_limited("AFC", final_standings_for_year, games, cutoff, year)
        nfc_i = process_conference_standings_multi_limited("NFC", final_standings_for_year, games, cutoff, year)
        combo_i = pd.concat([afc_i, nfc_i], ignore_index=True)

        # 4) only keep final cutoff rows
        final_cut_df = final_standings_for_year[final_standings_for_year["after_week"]==cutoff].copy()

        # merge
        merged_df = pd.merge(final_cut_df, combo_i[["team","seeding_impact"]], on="team", how="left")
        merged_df["seeding_impact"] = merged_df["seeding_impact"].fillna("N")

        # sort
        merged_df.sort_values(
            by=["afc_seed","nfc_seed","win_pct"],
            ascending=[True, True, False],
            inplace=True,
            na_position="last"
        )

        out_file = f"playoff_standings_{year}.csv"
        merged_df.to_csv(out_file, index=False)
        print(f"Finished => {out_file}\n")

    # B) Scrape official => "scraped_columns_{year}.csv"
    start_year, end_year = 2023, 2023
    for year in range(start_year, end_year+1):
        print(f"Scraping data for {year}...")
        df_scrape = scrape_playoff_teams(year)
        if df_scrape is not None and not df_scrape.empty:
            outf = f"scraped_columns_{year}.csv"
            df_scrape.to_csv(outf, index=False)
            print(f"Saved => {outf}")
        else:
            print(f"No data scraped for {year}.")

    # C) Merge => override seeds => "playoff_standings_final_{year}.csv"
    rng = range(2023,2024)
    merge_outputs_for_year(rng)
