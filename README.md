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
⭐ If you found this useful, feel free to star the repo!
