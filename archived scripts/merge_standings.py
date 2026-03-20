# merge_standings.py
import pandas as pd

def merge_outputs_for_year(years,
                           adv_prefix="playoff_standings",
                           scrape_prefix="scraped_columns",
                           out_prefix="playoff_standings_final"):
    for year in years:
        adv_file = f"{adv_prefix}_{year}.csv"
        scrape_file = f"{scrape_prefix}_{year}.csv"
        adv_df = pd.read_csv(adv_file)
        scp_df = pd.read_csv(scrape_file)

        # merge on 'team'
        merged_df = pd.merge(
            adv_df,
            scp_df,  # columns: [team, PF, PA, Net_Pts, etc.]
            on="team",
            how="left"
        )

        # optional sort
        merged_df.sort_values(
            by=["afc_seed","nfc_seed","win_pct"],
            ascending=[True,True,False],
            inplace=True,
            na_position="last"
        )

        out_file = f"{out_prefix}_{year}.csv"
        merged_df.to_csv(out_file, index=False)
        print(f"Merged => {out_file}")

if __name__=="__main__":
    years= range(2023,2024)
    merge_outputs_for_year(years)
