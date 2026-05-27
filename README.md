# ❤️ Heart Disease Risk Predictor

> An end-to-end Machine Learning project that predicts the risk of heart disease using clinical indicators from the UCI Cleveland Heart Disease Dataset.

---

## 🎯 Problem Statement

Cardiovascular disease is the **#1 cause of death globally**, accounting for 17.9 million lives each year (WHO). Early detection is critical — yet most risk assessment tools require expensive clinical tests or specialist consultations.

This project builds a **machine learning classifier** that predicts heart disease risk from 13 standard clinical indicators, achieving **86.67% accuracy and 0.9414 ROC-AUC**, deployed as a live interactive web application.

---

## 🚀 Live Demo

👉 **[Click here to try the app]([https://krishnahithajagannatham-cleveland-heart-disease-p-appapp-tbuun6.streamlit.app/))**

Enter patient vitals → Get instant risk prediction with probability score.

---

## 📊 Model Performance

| Model | Accuracy | F1 Score | ROC-AUC |
|---|---|---|---|
| **Random Forest** ✅ | **86.67%** | **0.8519** | **0.9414** |
| XGBoost | 86.67% | 0.8519 | 0.8917 |
| Logistic Regression | 83.33% | 0.8148 | 0.9498 |

> Random Forest and XGBoost tied on Accuracy and F1 Score. Random Forest was selected as the final model due to its higher ROC-AUC, making it more reliable for clinical risk stratification where ranking patients by risk probability matters more than raw accuracy.

---

## 📁 Project Structure

```
cleveland-heart-disease/
│
├── data/
│   ├── cleveland.csv          ← UCI Cleveland dataset
│   ├── X_train.npy            ← Scaled training features
│   ├── X_test.npy             ← Scaled test features
│   ├── y_train.npy            ← Training labels
│   └── y_test.npy             ← Test labels
│
├── notebooks/
│   ├── csvload.py             ← Dataset fetching from UCI repo
│   ├── eda.py                 ← Exploratory Data Analysis
│   ├── prepare_data.py        ← Preprocessing & train/test split
│   └── modelling.py           ← Model training & evaluation
│
├── models/
│   └── best_model.pkl         ← Final Random Forest model
│
├── app/
│   └── app.py                 ← Streamlit web application
│
├── README_assets/
│   ├── heatmap.png            ← Correlation heatmap
│   ├── confusion_matrices.png ← All 3 model confusion matrices
│   └── roc_curves.png         ← ROC curve comparison
│
├── requirements.txt
└── README.md
```

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.8+ | Core language |
| Pandas & NumPy | Data manipulation |
| Matplotlib & Seaborn | Visualizations |
| Scikit-learn | Preprocessing, modeling, evaluation |
| XGBoost | Gradient boosting classifier |
| Streamlit | Web app deployment |

---

## 📋 Dataset

**UCI Cleveland Heart Disease Dataset**
- **Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/45/heart+disease)
- **Original Samples:** 303 patients
- **After cleaning:** 297 patients (6 rows with missing values dropped)
- **Features:** 13 clinical indicators
- **Target:** Binary — 0 (No Disease) / 1 (Disease)
- **Class distribution:** ~54% No Disease / ~46% Disease — balanced, no SMOTE needed

| Feature | Description |
|---|---|
| `age` | Age in years |
| `sex` | Sex (1=Male, 0=Female) |
| `cp` | Chest pain type (1-4) |
| `trestbps` | Resting blood pressure (mmHg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl |
| `restecg` | Resting ECG results |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise induced angina |
| `oldpeak` | ST depression induced by exercise |
| `slope` | Slope of peak exercise ST segment |
| `ca` | Number of major vessels (0-3) |
| `thal` | Thalassemia type |

---

## ⚙️ How to Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/cleveland-heart-disease.git
cd cleveland-heart-disease
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Fetch dataset & prepare data
```bash
python notebooks/csvload.py
python notebooks/prepare_data.py
```

### 4. Run EDA & modeling
```bash
python notebooks/eda.py
python notebooks/modelling.py
```

### 5. Run the Streamlit app
```bash
streamlit run app/app.py
```

Open `http://localhost:8501` in your browser 🎉

---

## 📈 Key EDA Findings

![Correlation Heatmap](README_assets/heatmap.png)

- **thalach** has **-0.42** correlation with target — lower max heart rate = higher disease risk
- **thal** and **ca** are the strongest positive predictors (0.53 and 0.46)
- **chol** shows near-zero correlation (0.09) — weak standalone predictor
- No severe multicollinearity detected (max inter-feature correlation = 0.58)
- Class distribution is ~54/46 — balanced, SMOTE not required

---

## 🔄 ML Pipeline

```
Raw Data (303 patients, 13 features)
        ↓
EDA — correlation analysis, class distribution, missing value check
        ↓
Data Cleaning — dropped 6 rows with missing values (ca, thal)
        ↓
Feature Scaling — StandardScaler on all features
        ↓
Train/Test Split — 80/20, stratified (237 train / 60 test)
        ↓
Model Training — Logistic Regression, Random Forest, XGBoost
        ↓
Model Selection — Random Forest chosen (best Accuracy + ROC-AUC)
        ↓
Streamlit Deployment — live prediction with probability score
```

---

## 💡 What Makes This Project Different

- ✅ **Clean modular codebase** — separate scripts for data loading, EDA, preprocessing, modeling
- ✅ **Proper evaluation metrics** — ROC-AUC and F1, not just accuracy
- ✅ **Informed decisions** — chose NOT to apply SMOTE after confirming 54/46 balance
- ✅ **Model selection reasoning** — Random Forest selected over tied XGBoost based on ROC-AUC
- ✅ **Live deployed app** — recruiters can interact with it in one click
- ✅ **Clinical insight** — findings consistent with real cardiology literature

---


## ⚠️ Disclaimer

This project is for **educational purposes only** and is not intended for clinical use. Always consult a qualified medical professional for health decisions.

---

## 👩‍💻 Author

**Krishnahitha**  
