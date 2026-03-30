# Team mapping
team_mapping = {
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
    "Las Vegas Raiders": "LV",
    "Denver Broncos": "DEN",
    "Miami Dolphins": "MIA",
    "Los Angeles Chargers": "LAC",
    "Philadelphia Eagles": "PHI",
    "New England Patriots": "NE",
    "Los Angeles Rams": "LAR",
    "Seattle Seahawks": "SEA",
    "Dallas Cowboys": "DAL",
    "New York Giants": "NYG",
    "New York Jets": "NYJ",
    "Buffalo Bills": "BUF",
    "St. Louis Rams": "STL",
    "San Diego Chargers": "SD",
    "Oakland Raiders": "OAK",
    "Houston Oilers": "HOU_OILERS"
}

# Example of mapping team names
team_names = [
    "Detroit Lions", "Kansas City Chiefs", "Atlanta Falcons", "Carolina Panthers",
    "Cleveland Browns", "Cincinnati Bengals", "Jacksonville Jaguars", "Indianapolis Colts",
    "Washington Commanders", "Washington Redskins", "Arizona Cardinals", "Baltimore Ravens", "Houston Texans",
    "Tampa Bay Buccaneers", "Minnesota Vikings", "New Orleans Saints", "Tennessee Titans",
    "San Francisco 49ers", "Pittsburgh Steelers", "Green Bay Packers", "Chicago Bears",
    "Las Vegas Raiders", "Denver Broncos", "Miami Dolphins", "Los Angeles Chargers",
    "Philadelphia Eagles", "New England Patriots", "Los Angeles Rams", "Seattle Seahawks",
    "Dallas Cowboys", "New York Giants", "New York Jets", "Buffalo Bills"
]

mapped_abbreviations = [team_mapping[team] for team in team_names]

print(mapped_abbreviations)
