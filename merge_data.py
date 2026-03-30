import pandas as pd
import numpy as np
import os

# List to hold each year's DataFrame
dfs = []

# Loop through the years and read each CSV file
for year in range(2002, 2024):
    file_name = f"merged_playoff_results_{year}.csv"
    if os.path.exists(file_name):
        df_year = pd.read_csv(file_name)
        # Optionally, add a year column if not present in the data
        df_year['year_x'] = year  
        dfs.append(df_year)
    else:
        print(f"File not found: {file_name}")

# Concatenate all yearly DataFrames into one DataFrame
df = pd.concat(dfs, ignore_index=True)

# Standardize column names: convert to lowercase and remove extra spaces
df.columns = [col.strip().lower() for col in df.columns]

# Drop duplicate columns that may have been created (keeps first occurrence)
df = df.loc[:, ~df.columns.duplicated()]

# Convert the 'year_x' column to numeric, if needed.
df['year_x'] = pd.to_numeric(df['year_x'], errors='coerce')

# Create new columns for analysis.
df['bye'] = df['bye?'].apply(lambda x: 1 if str(x).upper() == 'Y' else 0)

# Create a 'rested' indicator based on the columns 'rested_3+' and 'rested_qb'
df['rested'] = df[['rested_3+', 'rested_qb']].apply(
    lambda row: 1 if any(str(val).upper() == 'Y' for val in row) else 0, axis=1
)

# Create a 'double_bye' indicator: team gets a bye and rested key players
df['double_bye'] = df.apply(lambda row: 1 if row['bye'] == 1 and row['rested'] == 1 else 0, axis=1)

# Create a binary outcome for a Super Bowl appearance/win (assuming 'deepest_round' equals "SuperBowl")
df['superbowl'] = df['deepest_round'].apply(lambda x: 1 if str(x).strip().lower() == 'superbowl' else 0)

# Optional: print a summary of key columns to check the cleaning
print(df[['team', 'year_x', 'bye', 'rested', 'double_bye', 'superbowl']].head())

# Write the cleaned DataFrame to an output CSV file
output_file = "merged_cleaned_playoff_data.csv"
df.to_csv(output_file, index=False)
print(f"Output written to {output_file}")
