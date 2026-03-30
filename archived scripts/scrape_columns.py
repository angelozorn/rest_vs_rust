import requests
from bs4 import BeautifulSoup
import pandas as pd
from team_mapping import team_mapping as full_name_to_abbrev  # <-- import your dictionary

base_url = "https://www.nfl.com/standings/conference/{}/REG"

def scrape_playoff_teams(year):
    url = base_url.format(year)
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/115.0.0.0 Safari/537.36"
        )
    }

    resp = requests.get(url, headers=headers)
    if resp.status_code != 200:
        print(f"Failed to retrieve data for {year}. Status code: {resp.status_code}")
        return None

    soup = BeautifulSoup(resp.text, "html.parser")
    standings_tables = soup.find_all('div', class_='d3-o-table--horizontal-scroll')
    if not standings_tables:
        print(f"No standings tables found for {year}.")
        return None

    playoff_teams_per_conference = 6 if year < 2020 else 7

    all_columns = []
    records = []
    conferences = ['AFC', 'NFC']
    for conf, table in zip(conferences, standings_tables):
        rows = table.find('tbody').find_all('tr')
        if not all_columns:
            header_row = table.find('thead').find_all('th')
            all_columns = ['Conference', 'Year'] + [header.text.strip() for header in header_row]

        for row in rows:
            cells = row.find_all('td')
            if len(cells) < len(all_columns) - 2:
                continue

            raw_team_name = cells[0].text.strip()
            clean_team_name = raw_team_name.split('\n')[0].strip()
            cell_values = [clean_team_name] + [cell.text.strip() for cell in cells[1:]]

            cell_values = [conf, year] + cell_values

            rank_str = cells[4].text.strip()
            try:
                rank = int(rank_str)
            except ValueError:
                continue

            if rank > playoff_teams_per_conference:
                continue

            records.append(dict(zip(all_columns, cell_values)))

    if not records:
        return None

    df = pd.DataFrame(records)

    # The site might label the first column "AFC Team" or "NFC Team"
    # We'll unify them by renaming to "team"
    if "AFC Team" in df.columns:
        df.rename(columns={"AFC Team": "team"}, inplace=True)
    elif "NFC Team" in df.columns:
        df.rename(columns={"NFC Team": "team"}, inplace=True)

    # Now 'team' still has full names like "Kansas City Chiefs"
    # So map them to abbreviations from team_mapping.py
    if "team" in df.columns:
        df["team"] = df["team"].map(full_name_to_abbrev)

    return df

# Step 2: produce 1 CSV per year
start_year = 2023
end_year = 2023

for year in range(start_year, end_year + 1):
    print(f"Scraping data for {year}...")
    playoff_teams = scrape_playoff_teams(year)
    if playoff_teams is not None and not playoff_teams.empty:
        out_file = f"scraped_columns_{year}.csv"
        playoff_teams.to_csv(out_file, index=False)
        print(f"Saved => {out_file}")
    else:
        print(f"No data scraped for {year}.")
