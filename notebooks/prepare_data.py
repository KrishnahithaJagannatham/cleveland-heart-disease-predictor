"""
Prepare train-test split from raw CSV and save as numpy arrays
Run this before preprocessing.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Get repo root
repo_root = Path(__file__).resolve().parent.parent
data_dir = repo_root / "data"

# Load raw data
df = pd.read_csv(data_dir / "cleveland.csv")
print(f"✅ Data loaded: {df.shape}")

# Check and handle missing values
print(f"Missing values before cleaning:\n{df.isnull().sum()}")
df = df.dropna()  # Drop rows with missing values
print(f"Data after removing NaN: {df.shape}")

# Prepare features and target
X = df.drop(columns=["num"])
y = df["num"].apply(lambda x: 1 if x > 0 else 0)  # Binary: 0=No disease, 1=Disease

print(f"Features: {X.shape}")
print(f"Target distribution:\n{y.value_counts()}")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Save as numpy arrays
np.save(data_dir / "X_train.npy", X_train)
np.save(data_dir / "X_test.npy", X_test)
np.save(data_dir / "y_train.npy", y_train.values)
np.save(data_dir / "y_test.npy", y_test.values)

print(f"\n✅ Data saved:")
print(f"  X_train: {X_train.shape}")
print(f"  X_test: {X_test.shape}")
print(f"  y_train: {y_train.shape}")
print(f"  y_test: {y_test.shape}")
