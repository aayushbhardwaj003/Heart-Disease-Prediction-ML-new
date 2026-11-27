# CardioGuard AI — Heart Health Prediction System

![Python](https://img.shields.io/badge/Python-3.10%2B-1D4ED8?style=flat-square&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.5%2B-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.1%2B-0284C7?style=flat-square)
![SHAP](https://img.shields.io/badge/Explainable%20AI-SHAP-0D9488?style=flat-square)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-UCI%20Cleveland%20(n%3D303)-0B2545?style=flat-square)

**Project Title:** Heart Disease Prediction Using Machine Learning  
**Application Name:** CardioGuard AI — Heart Health Prediction System  
**Domain:** Healthcare Machine Learning & Explainable AI (Academic B.Tech CSE Project)

> **Medical Disclaimer:** This project is intended strictly for educational and academic purposes. Its predictions must **not** be used as a substitute for professional medical diagnosis, treatment, or clinical decision-making.

---

## 1. Project Overview

CardioGuard AI is an end-to-end Machine Learning and interactive healthcare analytics application designed to assess heart disease risk indicators from clinical patient attributes. Built around the official **UCI Machine Learning Repository Heart Disease (Cleveland) Database**, the system implements leak-free preprocessing, stratified 5-fold cross-validation across five supervised learning algorithms, rigorous test-set evaluation, Explainable AI (SHAP, Permutation Importance, Random Forest Importance), and a multi-page Streamlit web dashboard.

---

## 2. Problem Statement

Cardiovascular disease remains a leading global cause of morbidity and mortality. Early risk screening using routine clinical measurements (blood pressure, serum cholesterol, resting ECG, exercise stress metrics) can support timely clinical triage. The engineering challenge is to build a transparent, reproducible, leak-free ML pipeline on a small clinical cohort ($n = 303$) without overfitting, while explaining which clinical features drive individual predictions.

---

## 3. Project Objectives

1. Acquire and preserve the official UCI Cleveland Heart Disease dataset ($303$ records, $14$ attributes) without combining external cohorts or synthetic records.
2. Convert angiographic disease status (`num`: $0\text{–}4$) into a binary classification target ($0$ = No Heart Disease, $1$ = Heart Disease Present).
3. Construct a strictly leak-free `ColumnTransformer` + `Pipeline` preprocessing workflow fitted only on the training partition.
4. Perform comprehensive Exploratory Data Analysis (EDA) across clinical features and demographic subgroups.
5. Train, tune, and compare five classification algorithms using identical 80:20 stratified splits and 5-fold stratified cross-validation.
6. Provide multi-level model explainability (Gini Importance, Permutation Importance, and SHAP) for both global behavior and single-patient predictions.
7. Deliver a responsive, healthcare-themed 6-page Streamlit dashboard (`CardioGuard AI`).

---

## 4. Dataset Source

- **Repository:** UCI Machine Learning Repository — Heart Disease Dataset (ID: 45)
- **URL:** https://archive.ics.uci.edu/dataset/45/heart+disease
- **Raw File Used:** `data/raw/processed.cleveland.data` (Cleveland Clinic Foundation cohort only)
- **Metadata File:** `data/raw/heart-disease.names`

---

## 5. Dataset Description

- **Total Records:** 303 patients
- **Raw Columns:** 14 (13 clinical features + `num` target)
- **Missing Values:** 6 entries encoded as `?` in the raw file (`ca`: 4 missing, `thal`: 2 missing; 0.14% of cells)
- **Target Transformation (`num` -> `target`):**
  - `0` $\rightarrow$ `0` (No Heart Disease: **164** patients, 54.1%)
  - `1, 2, 3, 4` $\rightarrow$ `1` (Heart Disease Present: **139** patients, 45.9%; breakdown: `1`: 55, `2`: 36, `3`: 35, `4`: 13)
- **Stratified Split (80:20, `random_state=42`):**
  - Training Set: **242** patients (`0`: 131, `1`: 111)
  - Untouched Test Set: **61** patients (`0`: 33, `1`: 28)

---

## 6. Feature Descriptions

| # | Feature | Clinical Name | Type | Description / Values |
|---|---|---|---|---|
| 1 | `age` | Age | Numerical | Patient age in years |
| 2 | `sex` | Sex | Binary | `1` = Male, `0` = Female |
| 3 | `cp` | Chest Pain Type | Categorical | `1` = Typical angina, `2` = Atypical angina, `3` = Non-anginal pain, `4` = Asymptomatic |
| 4 | `trestbps` | Resting Blood Pressure | Numerical | Resting blood pressure on hospital admission (mm Hg) |
| 5 | `chol` | Serum Cholesterol | Numerical | Serum cholesterol concentration (mg/dl) |
| 6 | `fbs` | Fasting Blood Sugar | Binary | `1` = > 120 mg/dl, `0` = $\le$ 120 mg/dl |
| 7 | `restecg` | Resting ECG | Categorical | `0` = Normal, `1` = ST-T wave abnormality, `2` = Left ventricular hypertrophy |
| 8 | `thalach` | Max Heart Rate | Numerical | Maximum heart rate achieved during exercise (bpm) |
| 9 | `exang` | Exercise-Induced Angina | Binary | `1` = Yes, `0` = No |
| 10 | `oldpeak` | ST Depression | Numerical | Exercise-induced ST depression relative to rest (mm) |
| 11 | `slope` | ST Segment Slope | Categorical | `1` = Upsloping, `2` = Flat, `3` = Downsloping |
| 12 | `ca` | Major Vessels Colored | Numerical | Number of major vessels (`0`–`3`) colored by fluoroscopy |
| 13 | `thal` | Thalassemia | Categorical | `3` = Normal, `6` = Fixed defect, `7` = Reversible defect |

---

## 7. Technology Stack

- **Programming:** Python 3, Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost, Joblib
- **Explainable AI:** SHAP, Scikit-learn Permutation Importance
- **Visualization:** Plotly, Matplotlib, Seaborn
- **Web Frontend:** Streamlit, Custom CSS (`assets/custom_styles.css`)

---

## 8. System Architecture

```text
Heart_Disease_Prediction/
├── .streamlit/
│   └── config.toml               # Enforced light-mode healthcare SaaS theme
├── app.py                        # 6-page CardioGuard AI Streamlit dashboard
├── run_pipeline.py               # End-to-end training, evaluation & explainability CLI
├── requirements.txt              # Project dependencies
├── README.md                     # Complete documentation
├── data/
│   ├── raw/                      # Untouched processed.cleveland.data & heart-disease.names
│   └── processed/                # cleveland_cleaned.csv, train_split.csv, test_split.csv
├── models/                       # Persisted Joblib pipelines (5 models + best_model.pkl)
├── notebooks/
│   └── exploratory_data_analysis.ipynb
├── src/
│   ├── data_loader.py            # Raw loading, '?' inspection, schema metadata
│   ├── preprocessing.py          # ColumnTransformer, stratified split, input validation
│   ├── model_training.py         # GridSearchCV, 5-fold CV, model persistence
│   ├── model_evaluation.py       # Test metrics, confusion matrices, ROC/PR plots
│   ├── prediction.py             # Saved pipeline inference & patient-level explanation
│   └── explainability.py         # RF importance, permutation importance & SHAP
├── results/
│   ├── model_comparison.csv
│   ├── cv_results.csv
│   └── evaluation_plots/         # Saved evaluation & SHAP plots
└── assets/
    └── custom_styles.css         # Healthcare dashboard styling
```

---

## 9. Data Preprocessing Methodology

1. Load `processed.cleveland.data` preserving `?` tokens for explicit missing-value audit.
2. Replace `?` with `NaN` and cast all 13 clinical features to `float64`; binarize `num` into `target` (`0` vs `1`).
3. Split data using stratified 80:20 partitioning (`train_test_split(..., stratify=y, random_state=42)`) **before** fitting any imputer, scaler, or encoder.
4. Build a `ColumnTransformer` inside each model's `Pipeline`:
   - **Numerical (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`, `ca`):** `SimpleImputer(strategy="median")` $\rightarrow$ `StandardScaler()`.
   - **Binary (`sex`, `fbs`, `exang`):** `SimpleImputer(strategy="most_frequent")`.
   - **Nominal Categorical (`cp`, `restecg`, `slope`, `thal`):** `SimpleImputer(strategy="most_frequent")` $\rightarrow$ `OneHotEncoder(handle_unknown="ignore")` producing 22 total encoded features.
5. No resampling or SMOTE is applied to the test set.

---

## 10. EDA Methodology

Implemented and executed in `notebooks/exploratory_data_analysis.ipynb` and mirrored interactively on Page 2 of the Streamlit dashboard:
- Raw schema, missing-value (`?`) audit, and descriptive statistics.
- Multi-class (`num`: 0–4) vs binary target distribution.
- Feature distributions split by heart disease status (age, sex, chest pain type, serum cholesterol, resting blood pressure, maximum heart rate).
- Heart disease prevalence across age brackets and sex.
- Pearson correlation heatmap and class-wise numerical boxplots.

---

## 11. ML Algorithms

All five algorithms use the exact same training/testing splits, 5-fold stratified CV (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`), and compact regularized `GridSearchCV` parameter spaces:

1. **Logistic Regression** — L2-regularized linear classifier (`C` tuned over `[0.05, 0.1, 0.5, 1.0, 3.0, 10.0]`).
2. **Random Forest Classifier** — Bagged tree ensemble (`n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`).
3. **XGBoost Classifier** — Regularized gradient-boosted trees (`max_depth` 2–4, `learning_rate`, `subsample`, `reg_lambda`).
4. **K-Nearest Neighbors (KNN)** — Distance-based classifier on scaled & encoded features (`n_neighbors`, `weights`, Manhattan/Euclidean `p`).
5. **Decision Tree Classifier** — Depth-pruned interpretable tree (`max_depth`, `min_samples_split`, `min_samples_leaf`, `criterion`).

Model selection uses the 5-fold CV composite average of **F1-Score**, **Recall**, and **ROC-AUC** computed exclusively on the training partition (`n = 242`).

---

## 12. Model Evaluation

### 5-Fold Stratified Cross-Validation (Training Set, $n = 242$)

| Model | CV Accuracy | CV Precision | CV Recall | CV F1-Score | CV Specificity | CV ROC-AUC | Composite |
|---|---:|---:|---:|---:|---:|---:|---:|
| **K-Nearest Neighbors** | 0.8427 | 0.8555 | 0.8008 | 0.8215 | 0.8772 | 0.9028 | **0.8417** |
| Random Forest | 0.8386 | 0.8416 | 0.8008 | 0.8183 | 0.8698 | 0.9030 | 0.8407 |
| Logistic Regression | 0.8469 | 0.8864 | 0.7743 | 0.8226 | 0.9077 | 0.9079 | 0.8349 |
| XGBoost | 0.8345 | 0.8549 | 0.7830 | 0.8121 | 0.8772 | 0.8930 | 0.8294 |
| Decision Tree | 0.7810 | 0.7934 | 0.7115 | 0.7464 | 0.8399 | 0.8456 | 0.7678 |

### Untouched Test Set Leaderboard ($n = 61$)

| Model | Accuracy | Precision | Recall (Sensitivity) | F1-Score | Specificity | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **K-Nearest Neighbors** | 0.8852 | 0.8387 | 0.9286 | 0.8814 | 0.8485 | 0.9578 |
| Random Forest | 0.8852 | 0.8387 | 0.9286 | 0.8814 | 0.8485 | 0.9535 |
| Logistic Regression | 0.8689 | 0.8125 | 0.9286 | 0.8667 | 0.8182 | 0.9600 |
| XGBoost | 0.8852 | 0.8621 | 0.8929 | 0.8772 | 0.8788 | 0.9470 |
| Decision Tree | 0.8033 | 0.7667 | 0.8214 | 0.7931 | 0.7879 | 0.8339 |

- **Why Sensitivity & Specificity Matter:** High sensitivity (recall) minimizes missed positive cases (False Negatives), while high specificity limits false alarms (False Positives) among healthy individuals.
- **Top Predictive Indicators (SHAP & Permutation Importance):** `Thalassemia (thal)`, `Major Vessels Colored (ca)`, `Chest Pain Type (cp)`, `ST Depression (oldpeak)`, and `ST Segment Slope (slope)`.

---

## 13. Installation Instructions

```bash
git clone https://github.com/aayushbhardwaj003/Heart-Disease-Prediction-ML-new.git
cd Heart-Disease-Prediction-ML-new
pip install -r requirements.txt
```

---

## 14. Execution Instructions

### Step 1: Run the ML Training, Evaluation & Explainability Pipeline
```bash
python run_pipeline.py
```

### Step 2: Launch the CardioGuard AI Streamlit Application
```bash
streamlit run app.py
```

### Step 3: Explore the EDA Notebook (Optional)
```bash
jupyter notebook notebooks/exploratory_data_analysis.ipynb
```

---

## 15. Screenshots & Generated Visual Artifacts

The Streamlit web application provides an interactive light-themed healthcare analytics UI across six pages:
1. **Home Dashboard** — Cohort KPIs, target balance donut, top SHAP drivers, and cross-model benchmark snapshot.
2. **Dataset Explorer** — Interactive filtering/search, raw `?` missingness audit, Pearson correlation heatmap, and feature distributions.
3. **Model Performance** — Full leaderboard with progress bars, ROC & Precision-Recall curves, confusion matrices, and 5-fold CV error bars.
4. **Heart Disease Prediction** — Clinical Inference Studio with quick patient presets (*Healthy Baseline*, *Borderline Profile*, *High-Risk Cardiac*), validated 13-feature input panels, risk gauge, cohort median comparison, and patient-level SHAP breakdown.
5. **Model Explainability** — Multi-method feature importance (Random Forest Gini, Permutation Importance, SHAP) and test-patient case inspector.
6. **About Project** — System architecture, methodology, limitations, and future scope.

### Evaluation & Explainability Visuals (`results/evaluation_plots/`)

| Model Comparison (Test Set) | ROC Curves (Test Set) |
|---|---|
| ![Test Set Comparison](results/evaluation_plots/model_comparison_test.png) | ![ROC Curves](results/evaluation_plots/roc_curves.png) |

| Confusion Matrices | 5-Fold Cross-Validation |
|---|---|
| ![Confusion Matrices](results/evaluation_plots/confusion_matrices.png) | ![5-Fold CV Comparison](results/evaluation_plots/cv_comparison.png) |

| Permutation Importance | SHAP Beeswarm Summary |
|---|---|
| ![Permutation Importance](results/evaluation_plots/permutation_importance.png) | ![SHAP Summary](results/evaluation_plots/shap_summary.png) |

---

## 16. Limitations

1. **Small Dataset Size ($n = 303$):** With only 242 training and 61 test records, individual misclassifications shift test percentages noticeably ($\approx 1.64\%$ per patient) and models remain vulnerable to sampling variance.
2. **Single Historical Cohort:** Data was collected at the Cleveland Clinic Foundation in 1988; demographic and clinical distributions may not generalize to modern or geographically diverse populations.
3. **Observational Associations Only:** Feature importance and SHAP contributions reflect statistical patterns learned from the training sample, not causal medical mechanisms.
4. **Not Clinically Validated:** This software has not undergone prospective clinical trials or regulatory review.

---

## 17. Future Scope

- External validation across larger, contemporary multi-center cardiology cohorts.
- Probability calibration (Platt scaling / isotonic regression) and decision-curve clinical utility analysis.
- Integration of longitudinal patient vitals and laboratory trends.
- Uncertainty quantification (conformal prediction intervals) for borderline risk profiles.
