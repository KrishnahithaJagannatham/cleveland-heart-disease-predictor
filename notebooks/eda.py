import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

# Get the repo root relative to this script
repo_root = Path(__file__).resolve().parent.parent
df = pd.read_csv(repo_root / "data" / "cleveland.csv")
df.shape
df.dtypes
df.isnull().sum()
df.describe()
df.duplicated().sum()
print("\nTarget Distribution:\n",df['num'].value_counts())
df['target'] = df['num'].apply(lambda x: 1 if x > 0 else 0)  # Convert to binary
df.drop('num',axis = 1 ,inplace = True)
df.head()
df['target'].value_counts()
plt.figure(figsize=(8, 5))
sns.countplot(x='target',data = df,palette='Blues',legend = 'False')
plt.title("class distribution")
plt.xlabel("Heart disease (0-No , 1-Yes)")
plt.ylabel("count")

assets_dir = repo_root / "README_assets"
assets_dir.mkdir(exist_ok=True)

# Save countplot
plt.savefig(assets_dir / 'countplot.png', dpi=150)
plt.close()

plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), annot=True, fmt='.2f', cmap='coolwarm', linewidths=0.5)
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.savefig(assets_dir / 'heatmap.png', dpi=150)
plt.close()

print("\nEDA complete! Visualizations saved to README_assets/")