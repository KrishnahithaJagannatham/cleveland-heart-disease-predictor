import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score, classification_report, confusion_matrix, RocCurveDisplay)
from xgboost import XGBClassifier

# Get repo root
repo_root = Path(__file__).resolve().parent.parent
data_dir = repo_root / "data"

# load processed data
X_train = np.load(data_dir / "X_train.npy")
X_test  = np.load(data_dir / "X_test.npy")
y_train = np.load(data_dir / "y_train.npy")
y_test  = np.load(data_dir / "y_test.npy")

print("Data loaded successfully ✅")
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
models = {
    "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
    
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    
    "XGBoost":             XGBClassifier(n_estimators=100,random_state=42,eval_metric='logloss',use_label_encoder=False)
}

print("Models defined ✅")
results = []

for name, model in models.items():
    # train
    model.fit(X_train, y_train)
    
    # predict
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # metrics
    acc     = accuracy_score(y_test, y_pred)
    f1      = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    
    results.append({
        "Model"    : name,
        "Accuracy" : round(acc * 100, 2),
        "F1 Score" : round(f1, 4),
        "ROC-AUC"  : round(roc_auc, 4)
    })
    
    print(f"✅ {name} trained")

# display results table
results_df = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False)
results_df = results_df.reset_index(drop=True)
results_df.index += 1
print("\n")
print(results_df)
fig, axes = plt.subplots(1, 3, figsize=(16, 4))

for ax, (name, model) in zip(axes, models.items()):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                ax=ax, cbar=False,
                xticklabels=['No Disease', 'Disease'],
                yticklabels=['No Disease', 'Disease'])
    ax.set_title(f'{name}')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')

plt.suptitle('Confusion Matrices — All Models', fontsize=14)
plt.tight_layout()
assets_dir = repo_root / "README_assets"
assets_dir.mkdir(exist_ok=True)
plt.savefig(assets_dir / 'confusion_matrices.png', dpi=150)
plt.close()
fig, ax = plt.subplots(figsize=(8, 6))

for name, model in models.items():
    RocCurveDisplay.from_estimator(
        model, X_test, y_test, 
        ax=ax, name=name
    )

ax.plot([0, 1], [0, 1], 'k--', label='Random baseline')
ax.set_title('ROC Curve Comparison — All Models')
ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig(assets_dir / 'roc_curves.png', dpi=150)
plt.close()
# get best model from results
best_model_name = results_df.iloc[0]['Model']
best_model = models[best_model_name]

y_pred = best_model.predict(X_test)

print(f"Best Model: {best_model_name}")
print("="*50)
print(classification_report(y_test, y_pred, 
      target_names=['No Disease', 'Disease']))
import pickle

best_model_name = results_df.iloc[0]['Model']
best_model = models[best_model_name]

models_dir = repo_root / "models"
models_dir.mkdir(exist_ok=True)

with open(models_dir / "best_model.pkl", "wb") as f:
    pickle.dump(best_model, f)

print(f"Best model saved: {best_model_name} ✅")
print("Saved to: models/best_model.pkl")