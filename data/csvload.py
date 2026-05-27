import os
import pandas as pd
from ucimlrepo import fetch_ucirepo

# Step 1 — check where we are
print("Working directory:", os.getcwd())

# Step 2 — create the data folder right here, no confusion
from pathlib import Path

root = Path(__file__).resolve().parent
output_dir = root
output_dir.mkdir(parents=True, exist_ok=True)
output_file = output_dir / "cleveland.csv"

# Step 3 — fetch the dataset
heart_disease = fetch_ucirepo(id=45)
X = heart_disease.data.features
y = heart_disease.data.targets

# Step 4 — combine and save
df = pd.concat([X, y], axis=1)
df.to_csv(output_file, index=False)

# Step 5 — confirm it worked
print("CSV saved! Shape:", df.shape)
print("File exists check:", output_file.exists())
print(df.head())