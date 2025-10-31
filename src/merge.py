import pandas as pd
import glob, os

# Path to folder with CSVs
path = "../data/data/"

all_files = glob.glob(os.path.join(path, "*.csv"))

dfs = []
for file in all_files:
    scenario = os.path.basename(file).split(".")[0]
    df = pd.read_csv(file)
    df["scenario"] = scenario
    dfs.append(df)

merged = pd.concat(dfs, ignore_index=True)
merged.to_csv("../data/data.csv", index=False)

print("Merged dataset shape:", merged.shape)
print("Scenarios:", merged["scenario"].unique())
