# CardioGuard AI — Heart Health Prediction System

![Python](https://img.shields.io/badge/Python-3.10%2B-1D4ED8?style=flat-square&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.5%2B-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.1%2B-0284C7?style=flat-square)
![SHAP](https://img.shields.io/badge/Explainable%20AI-SHAP-0D9488?style=flat-square)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-Kaggle%20CVD%20(70k)-0B2545?style=flat-square)

**Project Title:** Heart Disease Prediction Using Machine Learning  
**Application Name:** CardioGuard AI — Heart Health Prediction System  
**Domain:** Healthcare Machine Learning & Explainable AI (Academic B.Tech CSE Project)

> **Medical Disclaimer:** This project is intended strictly for educational and academic purposes. Its predictions must **not** be used as a substitute for professional medical diagnosis, treatment, or clinical decision-making.

---

## 1. Project Overview

CardioGuard AI is an end-to-end Machine Learning and interactive healthcare analytics application designed to assess cardiovascular disease risk indicators from clinical examination and lifestyle attributes. Built around the **70,000-record Kaggle Cardiovascular Disease Dataset (`cardio_train.csv`)**, the system performs transparent outlier cleaning, leak-free preprocessing, stratified 5-fold cross-validation across five supervised learning algorithms, untouched test evaluation, Explainable AI (`TreeExplainer` SHAP, Permutation Importance, Random Forest Gini Importance), and a light-themed 6-page Streamlit SaaS dashboard.

---

## 2. Problem Statement

Cardiovascular disease remains a leading global cause of morbidity and mortality. Early risk screening using routine medical examination measurements (age, blood pressure, anthropometrics, cholesterol/glucose tiers, and lifestyle habits) can support preventive triage. The engineering challenge is to clean noisy real-world physiological records without introducing train-test leakage, benchmark multiple ML models fairly at scale, and explain individual predictions transparently.

---

## 3. Project Objectives

1. Acquire and preserve the raw Kaggle Cardiovascular Disease dataset (**70,000** records, **13** columns).
2. Audit and remove duplicate rows and physiologically implausible blood pressure or anthropometric outliers transparently (**68,597** clean records retained).
3. Construct a strictly leak-free `ColumnTransformer` + `Pipeline` preprocessing workflow fitted only on the training partition.
4. Perform comprehensive Exploratory Data Analysis (EDA) across demographic, hemodynamic, and lifestyle factors.
5. Train, tune, and compare five classification algorithms using identical 80:20 stratified splits and 5-fold stratified cross-validation.
6. Provide multi-level Explainable AI (Random Forest Importance, Permutation Importance, and SHAP `TreeExplainer`) for global behavior and single-patient risk breakdowns.
7. Deliver a responsive, light-themed 6-page Streamlit dashboard (`CardioGuard AI`).

---

## 4. Dataset Source

- **Dataset:** Kaggle Cardiovascular Disease Dataset (`sulianova/cardiovascular-disease-dataset`)
- **Raw File Used:** `data/raw/cardio_train.csv` (70,000 medical examination records)

---

## 5. Dataset Description & Cleaning Audit

- **Raw Dimensions:** **70,000** rows × **13** columns (`id`, 11 examination/lifestyle features, `cardio` target)
- **Null Values:** `0`
- **Cleaning Audit (applied prior to splitting):**
  - Removed **24** exact duplicate records (excluding `id`)
  - Removed **1,379** physiologically implausible records (`ap_hi` outside `60–250` mm Hg, `ap_lo` outside `30–180` mm Hg, `ap_lo >= ap_hi`, `height` outside `120–220` cm, or `weight` outside `30–200` kg)
- **Final Cleaned Dataset (`data/processed/cardio_cleaned.csv`):** **68,597** records × **12** columns (`11` features + `target`)
  - `0` (No Cardiovascular Disease): **34,657** patients (**50.52%**)
  - `1` (Cardiovascular Disease Present): **33,940** patients (**49.48%**)
- **Stratified Split (80:20, `random_state=42`):**
  - Training Set: **54,877** patients
  - Untouched Test Set: **13,720** patients

---

## 6. Feature Descriptions

| # | Feature | Clinical Name | Type | Description / Values |
|---|---|---|---|---|
| 1 | `age_years` | Age | Numerical | Patient age converted from days (`age / 365.25`) to years |
| 2 | `gender` | Gender | Binary | `1` = Female, `2` = Male |
| 3 | `height` | Height | Numerical | Standing height in centimeters (`120–220` cm) |
| 4 | `weight` | Weight | Numerical | Body weight in kilograms (`30–200` kg) |
| 5 | `ap_hi` | Systolic Blood Pressure | Numerical | Systolic blood pressure (`60–250` mm Hg) |
| 6 | `ap_lo` | Diastolic Blood Pressure | Numerical | Diastolic blood pressure (`30–180` mm Hg; `< ap_hi`) |
| 7 | `cholesterol` | Cholesterol Level | Categorical | `1` = Normal, `2` = Above Normal, `3` = Well Above Normal |
| 8 | `gluc` | Glucose Level | Categorical | `1` = Normal, `2` = Above Normal, `3` = Well Above Normal |
| 9 | `smoke` | Smoking Status | Binary | `0` = Non-Smoker, `1` = Smoker |
| 10 | `alco` | Alcohol Intake | Binary | `0` = No, `1` = Yes |
| 11 | `active` | Physical Activity | Binary | `1` = Active, `0` = Inactive |

---

## 7. Technology Stack

- **Programming:** Python 3, Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost, Joblib
- **Explainable AI:** SHAP (`TreeExplainer`), Scikit-learn Permutation Importance
- **Visualization:** Plotly, Matplotlib, Seaborn
- **Web Frontend:** Streamlit (with `@st.fragment` partial reruns, `.streamlit/config.toml` light theme, and `assets/custom_styles.css`)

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
│   ├── raw/                      # Untouched cardio_train.csv (70,000 rows)
│   └── processed/                # cardio_cleaned.csv, train_split.csv, test_split.csv
├── models/                       # Persisted Joblib pipelines (5 models + best_model.pkl)
├── notebooks/
│   └── exploratory_data_analysis.ipynb
├── src/
│   ├── data_loader.py            # Raw loading, outlier audit, schema metadata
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

1. Load `cardio_train.csv` (`sep=";"`), drop `id` and exact duplicates, convert `age` from days to `age_years`, and filter physiologically implausible blood pressure and height/weight anomalies.
2. Perform stratified 80:20 partitioning (`54,877` train / `13,720` test, `random_state=42`) **before** fitting any imputer, scaler, or encoder.
3. Build a `ColumnTransformer` inside each model's `Pipeline`:
   - **Numerical (`age_years`, `height`, `weight`, `ap_hi`, `ap_lo`):** `SimpleImputer(strategy="median")` $\rightarrow$ `StandardScaler()`.
   - **Binary (`gender`, `smoke`, `alco`, `active`):** `SimpleImputer(strategy="most_frequent")` $\rightarrow$ `OneHotEncoder(drop="if_binary")`.
   - **Categorical (`cholesterol`, `gluc`):** `SimpleImputer(strategy="most_frequent")` $\rightarrow$ `OneHotEncoder(handle_unknown="ignore")`.

---

## 10. EDA Methodology

Implemented and executed in `notebooks/exploratory_data_analysis.ipynb` and mirrored interactively on Page 2 of the Streamlit dashboard:
- Raw dimensions, missingness, duplicate, and blood-pressure/anthropometric outlier audit.
- Target class balance (`50.52%` negative vs `49.48%` positive).
- Feature distributions split by diagnosis status (`age_years`, `ap_hi`, `ap_lo`, `weight`, `cholesterol`, `gender`).
- Pearson correlation heatmap and class-wise numerical means across all 68,597 cleaned records.

---

## 11. ML Algorithms

All five algorithms use identical stratified splits, 5-fold stratified CV (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`), and `GridSearchCV`:

1. **Logistic Regression**
2. **Random Forest Classifier**
3. **XGBoost Classifier** (`tree_method="hist"`)
4. **K-Nearest Neighbors (KNN)**
5. **Deep Neural Network (DNN)** (`MLPClassifier` multi-layer perceptron with ReLU, Adam, and early stopping)

Model selection uses the 5-fold CV composite average of **F1-Score**, **Recall**, and **ROC-AUC** computed exclusively on the training partition (`n = 54,877`).

---

## 12. Model Evaluation

### 5-Fold Stratified Cross-Validation (Training Set, $n = 54{,}877$)

| Model | CV Accuracy | CV Precision | CV Recall | CV F1-Score | CV Specificity | CV ROC-AUC | Composite |
|---|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost** (CV Champion) | **0.7344** | 0.7560 | **0.6839** | **0.7181** | 0.7838 | **0.8009** | **0.7343** |
| **Random Forest** | 0.7331 | 0.7543 | 0.6832 | 0.7170 | 0.7821 | 0.7998 | 0.7333 |
| **Deep Neural Network (DNN)** | 0.7332 | **0.7580** | 0.6779 | 0.7154 | 0.7874 | 0.7999 | 0.7310 |
| **K-Nearest Neighbors** | 0.7263 | 0.7449 | 0.6795 | 0.7107 | 0.7721 | 0.7872 | 0.7258 |
| **Logistic Regression** | 0.7280 | 0.7553 | 0.6661 | 0.7079 | **0.7886** | 0.7917 | 0.7219 |

### Untouched Test Set Leaderboard ($n = 13{,}720$)

| Model | Accuracy | Precision | Recall (Sensitivity) | F1-Score | Specificity | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **XGBoost** (Selected Model) | **0.7363** | 0.7577 | 0.6865 | 0.7204 | 0.7851 | **0.8052** |
| **Random Forest** | 0.7359 | 0.7549 | **0.6905** | **0.7212** | 0.7804 | 0.8039 |
| **Deep Neural Network (DNN)** | 0.7356 | **0.7647** | 0.6724 | 0.7156 | **0.7975** | 0.8024 |
| **K-Nearest Neighbors** | 0.7284 | 0.7455 | 0.6846 | 0.7138 | 0.7712 | 0.7901 |
| **Logistic Regression** | 0.7289 | 0.7562 | 0.6671 | 0.7088 | 0.7894 | 0.7922 |

- **Top Predictive Indicators (`TreeExplainer` SHAP & Permutation Importance):** `Systolic Blood Pressure (ap_hi)`, `Age`, `Cholesterol Level`, `Weight`, and `Diastolic Blood Pressure (ap_lo)`.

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
2. **Dataset Explorer** — Interactive record browser, raw outlier audit, Pearson correlation heatmap, and feature distributions.
3. **Model Performance** — Full leaderboard with progress bars, ROC & Precision-Recall curves, confusion matrices, and 5-fold CV error bars.
4. **Heart Disease Prediction** — Clinical Inference Studio with quick patient presets (*Healthy Baseline*, *Borderline Profile*, *High-Risk Cardiac*), validated 11-feature input panels, risk gauge, cohort median comparison, and patient-level SHAP breakdown.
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

1. **Coarse Biomarker Buckets:** Cholesterol and glucose are recorded as 3 discrete tiers (`1–3`) rather than exact continuous mg/dl lab values.
2. **Self-Reported Lifestyle Features:** Smoking, alcohol intake, and physical activity are binary self-reported indicators susceptible to reporting bias.
3. **Observational Associations Only:** SHAP and permutation importances reflect predictive associations in this screening dataset, not causal medical mechanisms.
4. **Not Clinically Validated:** Intended strictly for educational demonstration and must not replace clinical diagnosis.

---

## 17. Future Scope

- Continuous laboratory lipid panel and HbA1c feature integration.
- Probability calibration (Platt scaling / isotonic regression) and clinical decision-curve analysis.
- Prospective multi-center validation across diverse patient populations.
