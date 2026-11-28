This repo contains ML projects

# RandomForest
# CreditRiskAnalysis

> A **machine learning regression** project that predicts a customer's **average credit card spend for the next 3 months** (July, August & September) from their demographics and past banking behaviour. Capstone case study from **AnalytixLabs**.

---

## 📑 Table of Contents
1. [Objective](#-objective)
2. [Dataset](#-dataset)
3. [Tools & Libraries](#-tools--libraries)
4. [Methodology: Step-by-Step](#-methodology-step-by-step)
5. [Model & Results](#-model--results)
6. [Predictions Output](#-predictions-output)
7. [Limitations & Future Improvements](#-limitations--future-improvements)
8. [How to Run](#-how-to-run)
9. [Repository Structure](#-repository-structure)

---

## 🎯 Objective

Understanding how much each customer will spend on their credit card lets a bank **personalise offers, plan marketing campaigns and manage customer relationships**.

This project:
- Builds a **regression model** to predict `cc_cons` (average credit card spend over the next 3 months)
- Trains only on customers whose target value is **known**
- **Predicts the target for customers where it is missing**
- Validates the model using **RMSPE** (Root Mean Square Percentage Error), the metric specified in the problem statement

---

## 📂 Dataset

Three tables, all linked by the unique customer **`ID`** (**20,000 customers** in total):

| File | Shape | Description |
|------|-------|-------------|
| `CustomerDemographics` | 20,000 × 10 | Account type, gender, age, income level, employment tenure, tenure with bank, region code, net-banking flag, average days between transactions |
| `CustomerBehaviorData` | 20,000 × 39 | Credit/debit card spend and transaction counts (Apr–Jun), card limit, loan flags, investments, total debited/credited amounts, max credit amount, active EMI |
| `CreditConsumptionData` | 20,000 × 2 | **Target** `cc_cons`: average credit card spend in the next 3 months |

- **15,000** customers have a known target. They are used for **training and validation**.
- **5,000** customers have a **missing target**. These are the customers to **predict**.

> ⚠️ The dataset belongs to **AnalytixLabs** and is **not included** in this repository.

---

## 🛠 Tools & Libraries

- **Python 3** (Google Colab / Jupyter)
- **pandas**, **NumPy**: data handling
- **Matplotlib**, **Seaborn**: visualisation
- **scikit-learn**: `KNNImputer`, `SimpleImputer`, `OrdinalEncoder`, `OneHotEncoder`, `RFE`, `RandomForestRegressor`, `GridSearchCV`
- **openpyxl**: reading and writing Excel files

---

## 🔍 Methodology: Step-by-Step

**Pipeline:** `Load data → EDA → Train/Test split → Missing-value imputation → Outlier treatment → Feature encoding → Feature selection → Model building → Evaluation → Prediction`

### 1️⃣ Data loading & merging
- Loaded the three Excel files
- Verified that `ID` is **unique** in every table and that there are **no duplicated column names** (only `ID` is shared)
- Merged with **left joins on `ID`** with `validate='one_to_one'`, producing **20,000 rows × 49 columns**
- Checked for duplicate records (**none found**)

### 2️⃣ Exploratory Data Analysis (EDA)
- **Missing values:** the 5,000 missing targets, plus only a handful of missing values in a few feature columns
- **Data quality:** `gender`, `Income` and `account_type` each contained a stray **`0` placeholder**, which was treated as missing
- **Zero-variance features:** `personal_loan_active`, `vehicle_loan_active`, `personal_loan_closed`, `vehicle_loan_closed` and `loan_enq` each contain a **single value**, so they carry no predictive information and were **dropped**
- **Univariate analysis:** histograms, **skewness** and boxplots for numeric features; count plots for categorical features
- **Bivariate analysis:** scatter plots of numeric features vs the target, and bar plots of categorical features vs the target
- **Correlation heatmap** across numeric features

**Key observations**
- The **target is strongly right-skewed** (skewness of about **4.1**), as are most spend and investment features
- Many features have **heavy outliers**
- **Gender:** 17,287 M vs 2,712 F
- **Income:** 12,774 Medium, 5,612 Low, 1,613 High
- **Account type:** 16,925 current vs 3,074 saving
- **Region codes (1–10)** are fairly evenly distributed (about 1,900–2,100 customers each)
- `Avg_days_between_transaction` is **binary** (0 or 1)

### 3️⃣ Train / validation split
- Separated the **15,000 labelled** customers from the **5,000 unlabelled** ones
- Split the labelled data **80/20** into **12,000 train / 3,000 validation** rows (`random_state=123`)
- All preprocessing was **fitted on the training set only**, to **avoid data leakage**

### 4️⃣ Missing-value imputation
- **Numeric features:** `KNNImputer`
- **Categorical features:** `0` placeholders converted to NaN, then **most-frequent** imputation (`SimpleImputer`)

### 5️⃣ Outlier treatment
- **Winsorisation (capping)** of numeric features at the **1st and 99th percentiles**, computed from the training data and applied to the validation and prediction sets

### 6️⃣ Feature encoding
- **Income** → **Ordinal encoding** (`LOW < MEDIUM < HIGH`)
- **account_type, gender, region_code** → **One-hot encoding**
- Result: **53 features** after encoding

### 7️⃣ Feature selection
- **Recursive Feature Elimination (RFE)** with a Random Forest estimator, keeping the **top 15 features**:

| | |
|---|---|
| `cc_cons_apr`, `cc_cons_may`, `cc_cons_jun` | Past credit card spend |
| `dc_cons_apr`, `dc_cons_may`, `dc_cons_jun` | Past debit card spend |
| `cc_count_may`, `dc_count_jun` | Transaction counts |
| `card_lim` | Credit card limit |
| `max_credit_amount_apr`, `max_credit_amount_may`, `max_credit_amount_jun` | Maximum amount credited |
| `credit_amount_jun` | Total amount credited in June |
| `emi_active` | Monthly EMI on active loans |
| `NetBanking_Flag` | Net-banking usage |

### 8️⃣ Model building & hyperparameter tuning
- **Algorithm:** **Random Forest Regressor**
- **Tuning:** `GridSearchCV`, **5-fold CV**, **162 parameter combinations** (810 fits)
- **Best parameters:** `max_depth=3`, `max_features=5`, `max_leaf_nodes=4`, `min_samples_leaf=3`, `min_samples_split=2`, `n_estimators=10`

### 9️⃣ Evaluation
- Evaluated on the **held-out 3,000-row validation set** using **MSE, RMSE and RMSPE**
- Plotted **actual vs predicted** values

### 🔟 Scoring the unlabelled customers
- Applied the **same fitted** imputers, cap limits, encoders and selected features to the 5,000 customers with a missing target
- Generated predictions and exported them to Excel

---

## 📊 Model & Results

| Metric | Value |
|--------|------:|
| **Best CV score (R², 5-fold)** | **0.395** |
| **MSE** (validation) | 41,532,263 |
| **RMSE** (validation) | **6,444.55** |
| **RMSPE** (validation) | **97.46%** |

> The model is a **working baseline**. Percentage error is high because the target is skewed and varies widely across customers. See the next section for planned improvements.

---

## 📤 Predictions Output

- Predictions were generated for all **5,000 customers** with a missing `cc_cons`
- Saved as **`submission.xlsx`** with columns:

| Column | Description |
|--------|-------------|
| `ID` | Customer ID |
| `cc_cons` | Predicted average credit card spend for the next 3 months |

---

## 🚧 Limitations & Future Improvements

**Current limitations**
- The tuning grid was **tightly constrained** (shallow trees, only 4 leaves per tree, 10 trees), and the best values sat at the **edge of the grid**, so the model is likely **under-fitted**. Many customers receive the same predicted value.
- The **target is heavily right-skewed** and was modelled on its original scale
- Tuning optimised the default **R²**, not the **RMSPE** used for validation
- Validation relies on a **single 80/20 hold-out split**

**Planned improvements**
- 🔹 **Log-transform** the target (and skewed features) before modelling
- 🔹 **Widen the hyperparameter grid**: deeper trees, more estimators, no leaf cap
- 🔹 Try **Gradient Boosting models** (XGBoost, LightGBM, CatBoost)
- 🔹 **Feature engineering:** 3-month averages and trends of spend, spend-to-limit ratio, credit-to-debit ratios
- 🔹 Tune with a **custom RMSPE scorer**
- 🔹 Compare against other models (Linear/Ridge, Gradient Boosting) with **cross-validated RMSPE**

---
===================================================================================================================================================================

# XGBoost
# Network Intrusion

# 🛡️ Network Intrusion Detection System (IDS)

> A **machine learning** project that detects **network anomalies and attacks** from connection-level traffic data. It solves two problems: **binary classification** (Normal vs Attack) and **multi-class classification** (identifying the exact attack type). Case study from **AnalytixLabs**.

---

## 📑 Table of Contents
1. [Objective](#-objective)
2. [Dataset](#-dataset)
3. [Tools & Libraries](#-tools--libraries)
4. [Methodology: Step-by-Step](#-methodology-step-by-step)
5. [Results](#-results)
6. [Output Files](#-output-files)
7. [Limitations & Next Steps](#-limitations--next-steps)
8. [How to Run](#-how-to-run)
9. [Repository Structure](#-repository-structure)

---

## 🎯 Objective

Intrusion Detection Systems (IDS) monitor network traffic to flag **anomalies and attacks** before they compromise data. This project builds an ML-based IDS that solves **two tasks**:

- **1️⃣ Binary classification:** predict whether a network activity is **Normal** or an **Attack**
- **2️⃣ Multi-class classification:** predict the **type of activity**, one of 11 classes:
  `Normal`, `Back`, `Buffer Overflow`, `FTP Write`, `Guess Password`, `Neptune`, `N-Map`, `Port Sweep`, `Root Kit`, `Satan`, `Smurf`

A key challenge is **severe class imbalance**: some attack types have fewer than 10 records, while normal traffic has more than 570,000.

---

## 📂 Dataset

The data is split across **11 files**, one per activity type, all sharing the same **41 connection features**.

| Activity | Records |
|----------|--------:|
| **Normal** | 576,710 |
| **Neptune** | 227,228 |
| **Satan** | 5,019 |
| **Smurf** | 3,007 |
| **Port Sweep** | 2,964 |
| **N-Map** | 1,554 |
| **Back** | 968 |
| **Guess Password** | 53 |
| **Buffer Overflow** | 30 |
| **Root Kit** | 10 |
| **FTP Write** | 8 |
| **Total** | **817,551** |

**Feature groups (41 features)**
- 🔹 **Basic features:** duration, protocol type, service, flag, bytes transferred, etc.
- 🔹 **Content features:** failed logins, root shell, file creations, guest login, etc.
- 🔹 **Time-based traffic features:** connection counts and error rates over a 2-second window
- 🔹 **Host-based traffic features:** destination-host connection counts and error rates

**Feature types:** 3 nominal (`protocol_type`, `service`, `flag`), 6 binary (`land`, `logged_in`, `root_shell`, `su_attempted`, `is_host_login`, `is_guest_login`) and 32 numeric.

> ⚠️ The dataset belongs to **AnalytixLabs** and is **not included** in this repository.

---

## 🛠 Tools & Libraries

- **Python 3** (Google Colab / Jupyter)
- **pandas**, **NumPy**: data handling
- **Matplotlib**, **Seaborn**: visualisation
- **scikit-learn**: `OneHotEncoder`, `LabelEncoder`, `RFE`, `GridSearchCV`, metrics
- **imbalanced-learn**: `SMOTE` for oversampling
- **XGBoost**: `XGBClassifier`

---

## 🔍 Methodology: Step-by-Step

**Pipeline:** `Load → Combine → EDA → Train/Test split → Outlier capping → Encoding → Feature selection → SMOTE → Tuning → Evaluation → Save results`

### 1️⃣ Data loading & combining
- Loaded all **11 CSV files**
- Found that the **FTP Write** file had **no header row**, so it was reloaded with `header=None` and given the standard column names
- Created a new **`attack`** column from each file's activity name
- Appended everything into one dataset of **817,551 rows × 42 columns**
- Cleaned column names (stripped leading spaces and special characters)

### 2️⃣ Exploratory Data Analysis (EDA)
- Checked **missing values** (none) and **duplicate rows** (none)
- Reviewed **data types** and separated categorical from numeric features
- **Univariate analysis:** histograms and **skewness** for numeric features, count plots for categorical features
- **Bivariate analysis:** box plots of numeric features vs `attack`, and count plots of categorical features by `attack`
- **Findings:**
  - Severe **class imbalance** across attack types
  - Many features are **extremely right-skewed** (e.g. `wrong_fragment`, `urgent`, `num_failed_logins`, `duration`)
  - Because **XGBoost** is tree-based, skewed features were not transformed

### 3️⃣ Train / test split
- **80/20 split:** **654,040 train** and **163,511 test** records (`random_state=123`)
- All preprocessing was **fitted on the training set only**, to avoid data leakage

### 4️⃣ Outlier treatment
- **Winsorisation:** numeric features were capped at the **1st and 99th percentiles** of the training data, and the same limits were applied to the test data

### 5️⃣ Feature encoding
- **One-hot encoding** of the nominal features `protocol_type`, `service` and `flag` (`handle_unknown='ignore'`)
- Binary features were kept as they were
- Result: **118 features** after encoding

### 6️⃣ Feature selection
- **Recursive Feature Elimination (RFE)** with an XGBoost estimator
- **Binary task:** reduced to **10 features**: `src_bytes`, `srv_count`, `same_srv_rate`, `dst_host_srv_serror_rate`, plus one-hot columns for `protocol_type`, `service` and `flag`
- **Multi-class task:** reduced to **5 features**

### 7️⃣ Handling class imbalance
- **SMOTE** (Synthetic Minority Over-sampling Technique) was applied to the **training data only**, so the test set stays untouched

### 8️⃣ Model building & hyperparameter tuning
- **Algorithm:** **XGBoost Classifier**
- **Tuning:** `GridSearchCV` with **5-fold CV** over learning rate (0.5, 0.1) and max depth (3, 5), with 100 estimators and 0.8 row/column subsampling
- **Best parameters (both tasks):** `learning_rate=0.5`, `max_depth=5`, `n_estimators=100`, `subsample=0.8`, `colsample_bytree=0.8`

### 9️⃣ Evaluation
- **Binary:** classification report and confusion matrix on the **163,511-record held-out test set**
- **Multi-class:** cross-validation accuracy on the training data (see limitations below)

---

## 📊 Results

### Binary classification (Normal vs Attack)

| Metric | Value |
|--------|------:|
| **Best CV accuracy** | **99.97%** |
| **Test accuracy** | **~100%** |
| **Precision / Recall / F1** (both classes) | **1.00** |
| **Test samples** | 163,511 (115,461 Normal, 48,050 Attack) |

### Multi-class classification (11 classes)

| Metric | Value |
|--------|------:|
| **Best CV accuracy** (5-fold, 5 selected features) | **92.82%** |

**Class label mapping:** `0` Back, `1` Buffer Overflow, `2` FTP Write, `3` Guess Password, `4` N-Map, `5` Neptune, `6` Normal, `7` Port Sweep, `8` Root Kit, `9` Satan, `10` Smurf

---

## 📤 Output Files

| File | Content |
|------|---------|
| `binary_results.csv` | Predicted `Normal` / `Attack` label for each test record |
| `multiclass_results.csv` | Predicted activity type for each record |

---

## 🚧 Limitations & Next Steps

- **Multi-class test evaluation:** the multi-class model was validated by cross-validation, and a per-class report on the held-out test set is still to be added. This matters most for the very rare classes (**FTP Write, Root Kit, Buffer Overflow, Guess Password**).
- **SMOTE inside cross-validation:** SMOTE was applied *before* `GridSearchCV`, so synthetic samples can appear in validation folds and make CV scores optimistic. Using an `imblearn.pipeline.Pipeline` (SMOTE + model) fixes this.
- **Very rare classes:** with only 8–30 real examples, SMOTE-generated samples may not represent real attacks well. Techniques such as class weights, anomaly detection or collecting more samples could help.
- **Small tuning grid:** only 4 hyperparameter combinations were tried.
- **Near-perfect binary scores** are typical of this kind of benchmark data and may not carry over to real-world traffic. Validating on newer, unseen traffic is recommended.
- **Future improvements:** stratified splits, per-class precision/recall/F1 and confusion matrix for the multi-class model, feature importance analysis, and comparison with Random Forest and LightGBM.

---

⭐ If you found this useful, feel free to star the repo!
