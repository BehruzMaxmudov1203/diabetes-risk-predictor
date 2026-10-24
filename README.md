# 🩺 Diabetes Diagnosis & Early Risk Prediction using Machine Learning

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Status](https://img.shields.io/badge/Status-Completed-success.svg)]()

> An end-to-end Machine Learning project designed to detect diabetes early based on diagnostic medical measurements. Includes clinical data cleaning, exploratory data analysis, multi-model benchmarking, interpretability analysis, and a modular Python inference pipeline.

---

## 📑 Table of Contents
- [Overview](#-overview)
- [Dataset Description](#-dataset-description)
- [Methodology & Architecture](#-methodology--architecture)
- [Exploratory Data Analysis (EDA)](#-exploratory-data-analysis-eda)
- [Model Performance & Evaluation](#-model-performance--evaluation)
- [Feature Importance & Clinical Insights](#-feature-importance--clinical-insights)
- [Project Directory Structure](#-project-directory-structure)
- [Installation & Quickstart](#-installation--quickstart)
- [CLI Inference](#-cli-inference)
- [Roadmap & Next Steps](#-roadmap--next-steps)
- [License](#-license)
- [Author](#-author)

---

## 📌 Overview

Diabetes mellitus is a chronic metabolic disorder affecting hundreds of millions of people worldwide. Early diagnosis is critical to avoid severe complications such as cardiovascular disease, neuropathy, and kidney failure.

This project uses diagnostic measurements from female patients (at least 21 years old of Pima Indian heritage) to predict whether a patient has diabetes. The primary evaluation metric is **ROC-AUC (Receiver Operating Characteristic - Area Under Curve)**, which guarantees optimal discrimination between diabetic and healthy individuals even under class imbalance.

---

## 📊 Dataset Description

The dataset consists of **768 observations** and **9 attributes**:

| Feature Name | Description | Type | Physiological Note |
| :--- | :--- | :--- | :--- |
| **`Pregnancies`** | Number of times pregnant | Integer | Can legitimately be 0 |
| **`Glucose`** | Plasma glucose concentration (2 hrs in an oral glucose tolerance test) | Float | `0` represents a missing measurement |
| **`BloodPressure`** | Diastolic blood pressure (mm Hg) | Float | `0` represents a missing measurement |
| **`SkinThickness`** | Triceps skin fold thickness (mm) | Float | `0` represents a missing measurement |
| **`Insulin`** | 2-Hour serum insulin (mu U/ml) | Float | `0` represents a missing measurement |
| **`BMI`** | Body mass index ($weight\ in\ kg / (height\ in\ m)^2$) | Float | `0` represents a missing measurement |
| **`DiabetesPedigreeFunction`** | Genetic score estimating diabetes risk based on family history | Float | Continuous genetic score |
| **`Age`** | Age in years | Integer | Continuous |
| **`Outcome`** | Target variable | Binary | **`0`**: Healthy, **`1`**: Diabetic |

---

## ⚙️ Methodology & Architecture

```mermaid
flowchart LR
    A["Raw Data\n(768 samples)"] --> B["Clinical Data Imputation\n(Replace invalid 0s with median)"]
    B --> C["Stratified Train/Test Split\n(80% Train / 20% Test)"]
    C --> D["Feature Scaling\n(StandardScaler)"]
    D --> E["Model Training & Tuning\n(Logistic Regression, RF, SVM)"]
    E --> F["Evaluation\n(ROC-AUC, Confusion Matrix)"]
    F --> G["Model Export & CLI Inference\n(joblib)"]
```

1. **Physiologically Informed Imputation**:
   Biological parameters such as *Glucose*, *BloodPressure*, *SkinThickness*, *Insulin*, and *BMI* cannot realistically be zero for a living patient. These invalid zero entries were mapped to `NaN` and imputed using the median of each respective column to preserve sample size without corrupting statistical distributions.
2. **Stratified Splitting**:
   Data was partitioned into 80% training and 20% testing sets using stratified sampling to preserve the 65:35 class distribution.
3. **Feature Scaling**:
   Standardization (`StandardScaler`) was applied to prevent distance-sensitive algorithms (SVM, Logistic Regression) from being skewed by different measurement scales.
4. **Model Comparison**:
   Three distinct machine learning paradigms were trained and evaluated:
   - Linear Parametric: **Logistic Regression**
   - Ensemble Tree-Based: **Random Forest Classifier**
   - Maximum Margin: **Support Vector Classifier (SVC)**

---

## 📈 Exploratory Data Analysis (EDA)

### 1. Patient Class Distribution
The dataset shows mild class imbalance: 500 healthy patients (Outcome = 0) vs. 268 diabetic patients (Outcome = 1). Stratified sampling and ROC-AUC evaluation account for this distribution.

<p align="center">
  <img src="assets/target_distribution.png" width="550" alt="Target Distribution">
</p>

### 2. Glucose Concentration vs Diabetes Diagnosis
Patients diagnosed with diabetes exhibit significantly higher plasma glucose levels compared to non-diabetic individuals.

<p align="center">
  <img src="assets/glucose_distribution.png" width="750" alt="Glucose Distribution">
</p>

---

## 🏆 Model Performance & Evaluation

Models were benchmarked using Stratified 5-Fold cross-validation and tested on unseen evaluation samples:

| Model | Test ROC-AUC | Interpretability | Primary Advantage |
| :--- | :---: | :---: | :--- |
| **Support Vector Machine (SVC)** | **~0.825** | Medium | High separation margin in standardized space |
| **Logistic Regression** | **~0.822** | **Very High** | Direct odds-ratio clinical interpretation |
| **Random Forest** | **~0.819** | Medium | Captures non-linear feature interactions |

### Confusion Matrix & ROC Curve (Best Model)

<p align="center">
  <img src="assets/model_evaluation.png" width="900" alt="Confusion Matrix and ROC Curve">
</p>

The model achieves strong discrimination with an AUC of **~0.82**, correctly identifying true diabetic cases while minimizing false negatives.

---

## 🔍 Feature Importance & Clinical Insights

To ensure clinical transparency, we examine the standardized coefficients from Logistic Regression:

<p align="center">
  <img src="assets/feature_importance.png" width="750" alt="Feature Importance">
</p>

### Key Clinical Findings:
1. **Glucose** is the single strongest positive predictor of diabetes diagnosis ($\beta > 1.0$).
2. **BMI (Body Mass Index)** is the second strongest determinant, confirming obesity as a primary modifiable risk factor.
3. **Diabetes Pedigree Function (Genetics)** and **Age** are consistent secondary drivers.
4. **Clinical Actionability**: Healthcare providers can deploy this pipeline as a preliminary screening mechanism to prioritize patients for oral glucose tolerance testing, reducing diagnostic turnaround time and medical expenses.

---

## 📁 Project Directory Structure

```
Diabetes_diagnosis/
├── .gitignore                   # Git ignore configurations
├── LICENSE                      # MIT Open Source License
├── README.md                    # Project documentation & visual summary
├── requirements.txt             # Python dependencies
├── Diabetes_diagnosis.ipynb     # Interactive Jupyter research notebook
├── assets/                      # High-resolution plots for reports & README
│   ├── feature_importance.png
│   ├── glucose_distribution.png
│   ├── model_evaluation.png
│   └── target_distribution.png
├── data/
│   └── diabetes.csv             # Pima Indians diabetes dataset
└── src/
    ├── __init__.py
    ├── train.py                 # Pipeline: data loading, preprocessing, model training & export
    └── predict.py               # CLI tool for single-patient diagnosis inference
```

---

## 🚀 Installation & Quickstart

### 1. Clone the repository
```bash
git clone https://github.com/BehruzMaxmudov1203/diabetes-risk-predictor.git
cd diabetes-risk-predictor
```

### 2. Create and activate virtual environment
```bash
# On Linux / macOS
python3 -m venv venv
source venv/bin/activate

# On Windows
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the Jupyter Notebook
```bash
jupyter lab Diabetes_diagnosis.ipynb
```

### 5. Run the Modular Training Pipeline
```bash
python src/train.py --data data/diabetes.csv --save-dir models
```

---

## 💻 CLI Inference

You can predict the diabetes risk for a new patient profile directly from your terminal:

```bash
python src/predict.py \
  --glucose 175 \
  --bmi 34.2 \
  --age 46 \
  --pregnancies 3 \
  --bp 78 \
  --skin 25 \
  --insulin 120 \
  --dpf 0.58
```

**Sample Output:**
```
=============================================
PATIENT SCREENING REPORT
=============================================
Glucose: 175.0 mg/dL | BMI: 34.2 | Age: 46.0
Diabetes Probability : 81.34%
Predicted Diagnosis   : DIABETIC (Risk High)
=============================================
```

---

## 🔮 Roadmap & Next Steps

- [x] Medical data cleaning & median imputation of invalid 0s
- [x] Multi-model training (Logistic Regression, Random Forest, SVM)
- [x] ROC-AUC model evaluation & confusion matrix
- [x] Modular CLI training and inference scripts
- [ ] Implement XGBoost / LightGBM with Hyperopt parameter search
- [ ] Address class imbalance using SMOTE or focal loss
- [ ] Deploy an interactive web application using **Streamlit**
- [ ] Containerize application with **Docker**

---

## 📄 License

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for details.

---

## 👨‍💻 Author

**Behruz Maxmudov**
* GitHub: [@BehruzMaxmudov1203](https://github.com/BehruzMaxmudov1203)
* Email: [behruzmaxmudov263@gmail.com](mailto:behruzmaxmudov263@gmail.com)
