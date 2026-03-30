import pandas as pd

def merge_playoff_files(
    file1="playoff_standings_final_2023.csv",
    file2="NFL Playoff Teams Final Game Results Updated_2023.csv",
    output_file="merged_playoff_results_2023.csv"
):
    """
    Merges two CSV files:
      1) 'playoff_standings_final_2023.csv' which has a 'team' column 
         (e.g. "KC", "BUF", "LAR", etc.)
      2) 'NFL Playoff Teams Final Game Results Updated_2023.csv' which 
         has an 'Abbreviation' column (e.g. "KC", "BUF", "LA", etc.)

    We do an INNER JOIN on short codes, 
    so only teams that appear in both files remain.
    If necessary, we fix the Rams mismatch in the second file 
    (e.g. "LA" => "LAR") so they match the first.

    Writes the merged result to 'merged_playoff_results_2023.csv'.
    """

    # 1) Read both files
    df1 = pd.read_csv(file1)
    df2 = pd.read_csv(file2)

    # 2) Check how the Rams are labeled:
    #    If the second file uses "LA" for the Rams but the first file has "LAR",
    #    we unify them by converting "LA" -> "LAR" in df2["Abbreviation"].
    #    If your first file truly uses "LAR" for the Rams, do the fix below:
    df2.loc[df2["Abbreviation"] == "LA", "Abbreviation"] = "LAR"

    # 3) Merge on the short code columns:
    #    df1 => 'team' 
    #    df2 => 'Abbreviation'
    #    how="inner" => only teams present in both DataFrames
    merged = pd.merge(
        df1,
        df2,
        how="inner",
        left_on="team",
        right_on="Abbreviation"
    )

    # 4) Write the merged DataFrame
    merged.to_csv(output_file, index=False)
    print(f"Merged file saved to '{output_file}'. Rows: {merged.shape[0]}")


if __name__ == "__main__":
    merge_playoff_files()
