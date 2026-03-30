import pandas as pd

# Load the dataset
data = pd.read_csv('NFL Bye Teams Final Game Results Updated.csv')

# Add SuperBowlWin column
data['SuperBowlWin'] = ((data['Final Round'] == 'SuperBowl') & (data['Result'] == 'Win')).astype(int)

# Add PlayoffSuccessScore column
def calculate_success_score(row):
    if row['Final Round'] == 'Division':
        return 1
    elif row['Final Round'] == 'ConfChamp':
        return 2
    elif row['Final Round'] == 'SuperBowl':
        if row['Result'] == 'Win':
            return 4
        else:
            return 3
    return 0  # Default in case of unexpected values

data['PlayoffSuccessScore'] = data.apply(calculate_success_score, axis=1)

# Save the updated dataset
data.to_csv('updated_dataset.csv', index=False)

print("Columns 'SuperBowlWin' and 'PlayoffSuccessScore' added successfully.")
