# Online Shoppers Purchasing Intention Prediction

An end-to-end machine learning project that predicts whether an online shopping session will result in a purchase, based on session-level user behavior data. The project follows a rigorous ML pipeline — from exploratory data analysis and feature engineering through multi-model comparison with hyperparameter tuning — and culminates in a Streamlit web application for real-time predictions.

---

## Highlights

- **Comprehensive ML Pipeline** — The notebook spans the full lifecycle: data loading, EDA, feature engineering, preprocessing, class balancing (SMOTETomek), model training (5 default + 5 tuned + 5 bonus advanced models), evaluation, cross-validation, and overfitting analysis.
- **15 Classification Models Trained & Compared** — The project benchmarks an unusually broad set of algorithms: KNN, Naive Bayes, Logistic Regression, Decision Tree, Random Forest (core 5), plus SVM, XGBoost, LightGBM, CatBoost, and Extra Trees (bonus 5), each with both default and GridSearchCV/RandomizedSearchCV-tuned hyperparameters.
- **SMOTETomek Class Balancing** — The target variable is imbalanced (~85% non-purchase). SMOTETomek (a hybrid of SMOTE oversampling and Tomek link undersampling) is applied to the training set to improve minority class recall without sacrificing precision.
- **RobustScaler & Feature Engineering** — Derived features like `TotalPages`, `TotalDuration`, `BounceExitRatio`, and `EngagementScore` are engineered. `RobustScaler` (median/IQR-based) is used instead of `StandardScaler` to handle outliers in the heavily skewed session-duration features.
- **Cross-Validation & Overfitting Analysis** — Stratified k-fold CV is applied to all models, with mean ± std scores reported. An overfitting analysis compares train-test gaps, flagging models like SVM (Tuned) with a 25.78% gap as overfit.
- **Streamlit Deployment** — Two Streamlit apps are included: a demo version with simulated predictions and a production version that loads the trained Random Forest model (`rf_model.pkl`) for real inference with batch prediction support.

---

## Project Structure

```
online-shoppers-intention-ml/
├── README.md                                        # Project documentation
├── requirements.txt                                 # Python dependencies
├── .gitignore                                       # Git ignore rules
│
├── notebook/
│   └── final.ipynb                                  # Complete ML pipeline (103 cells)
│
├── data/
│   └── online_shoppers_intention.csv                # Dataset (12,330 sessions, 18 features)
│
├── src/
│   ├── deployment_app.py                            # Streamlit demo app (simulated predictions)
│   ├── deployment_app_production.py                 # Streamlit production app (real model inference)
│   ├── launch_demo.bat / .ps1                       # Launch scripts (Windows)
│   └── launch_production.bat / .ps1                 # Launch scripts (Windows)
│
├── results/
│   ├── all_models_comparison.csv                    # All 15 models ranked by F1-Score
│   ├── default_models_results.csv                   # 5 default models metrics
│   ├── tuned_models_results.csv                     # 5 tuned models metrics + best params
│   ├── cv_results_summary.csv                       # Stratified k-fold CV scores
│   └── overfitting_analysis.csv                     # Train-test gap analysis
│
└── charts/
    ├── confusion_matrices_all_models.png            # All confusion matrices grid
    ├── comprehensive_models_comparison.png          # Full model comparison chart
    ├── default_models_comparison.png                # Default models bar chart
    ├── tuned_models_comparison.png                  # Tuned models bar chart
    ├── default_vs_tuned_comparison_6_subplots.png   # Side-by-side default vs tuned
    ├── cv_metrics_comparison.png                    # Cross-validation metrics
    ├── bonus_advanced_models_comparison.png          # Bonus models comparison
    ├── cm_*.png                                     # Individual confusion matrices (30 plots)
    └── ...                                          # Additional visualization plots
```

---

## Problem Statement

E-commerce businesses need to understand which browsing sessions are likely to convert into purchases. Identifying purchase intent in real time enables targeted interventions — personalized recommendations, timed discounts, live chat offers — that can significantly increase conversion rates. This project builds a binary classifier to predict the `Revenue` target variable (True/False) from session-level features.

---

## Dataset

The **Online Shoppers Intention** dataset from the UCI Machine Learning Repository contains 12,330 sessions with 18 features:

| Feature | Description |
|---------|-------------|
| `Administrative` | Number of administrative pages visited |
| `Administrative_Duration` | Total time on administrative pages (seconds) |
| `Informational` | Number of informational pages visited |
| `Informational_Duration` | Total time on informational pages (seconds) |
| `ProductRelated` | Number of product-related pages visited |
| `ProductRelated_Duration` | Total time on product pages (seconds) |
| `BounceRates` | Average bounce rate of visited pages |
| `ExitRates` | Average exit rate of visited pages |
| `PageValues` | Average page value (goal conversion metric) |
| `SpecialDay` | Closeness to special days (e.g., Mother's Day) |
| `Month` | Month of the session |
| `OperatingSystems` | Operating system code |
| `Browser` | Browser code |
| `Region` | Geographic region code |
| `TrafficType` | Traffic source type code |
| `VisitorType` | New / Returning / Other |
| `Weekend` | Whether the session occurred on a weekend |
| `Revenue` | **Target** — whether the session resulted in a purchase |

The dataset is imbalanced: approximately 84.5% of sessions do not result in a purchase, and only 15.5% do.

---

## Methodology

### 1. Exploratory Data Analysis (EDA)

- Feature type identification (numerical, binary, ordinal, nominal)
- Missing values analysis (none found)
- Feature distribution analysis (histograms for numerical, count plots for categorical)
- Correlation heatmap and target correlation ranking
- Class distribution visualization showing the severe imbalance

### 2. Feature Engineering

Several derived features are created to capture higher-level session behavior:

- **`TotalPages`** — Sum of Administrative + Informational + ProductRelated pages
- **`TotalDuration`** — Total time spent across all page types
- **`BounceExitRatio`** — BounceRates / ExitRates (capturing relative bounce behavior)
- **`EngagementScore`** — Composite metric combining page views and duration

### 3. Preprocessing Pipeline

1. **Outlier Handling** — IQR-based clipping on numerical features to limit the influence of extreme session durations
2. **Encoding** — Ordinal encoding for `Month` (preserving calendar order), label encoding for other categoricals
3. **Train/Validation/Test Split** — 70/15/15 stratified split maintaining the class ratio
4. **SMOTETomek Balancing** — Applied only to the training set; generates synthetic minority samples while removing borderline Tomek links
5. **RobustScaler** — Fit on the balanced training set, then applied to validation and test sets

### 4. Model Training & Evaluation

**Core Models (Default + Tuned):**

| # | Model | Tuning Method |
|---|-------|---------------|
| 1 | K-Nearest Neighbors | GridSearchCV |
| 2 | Gaussian Naive Bayes | GridSearchCV |
| 3 | Logistic Regression | GridSearchCV |
| 4 | Decision Tree | GridSearchCV |
| 5 | Random Forest | RandomizedSearchCV |

**Bonus Advanced Models (Default + Tuned):**

| # | Model | Tuning Method |
|---|-------|---------------|
| 6 | Support Vector Machine | GridSearchCV |
| 7 | XGBoost | GridSearchCV |
| 8 | LightGBM | GridSearchCV |
| 9 | CatBoost | GridSearchCV |
| 10 | Extra Trees | GridSearchCV |

**Evaluation Metrics:** Accuracy, Precision, Recall, F1-Score for every model (default & tuned), plus confusion matrices and comparative visualizations.

### 5. Cross-Validation & Overfitting Analysis

- Stratified k-fold CV applied to all models
- Mean ± std scores for Accuracy, Precision, Recall, F1
- Overfitting assessment based on train-test accuracy gap:
  - **Acceptable** (< 5% gap): Random Forest, XGBoost, LightGBM, CatBoost, Extra Trees
  - **Overfitted** (> 5% gap): SVM (Tuned) with 25.78% gap

### 6. Best Model

The **LightGBM (Tuned)** model achieved the highest overall F1-Score of **0.9333** with a test accuracy of **96.84%**, followed closely by CatBoost (Tuned) at 0.9313 F1 and Random Forest (Tuned) at 0.9289 F1. The tuned Random Forest model was selected for deployment due to its strong performance and well-understood behavior.

---

## Streamlit Deployment

### Demo App (Simulated)

```bash
cd src
streamlit run deployment_app.py
```

The demo version provides a full UI with single prediction, batch prediction, and model insights tabs. Predictions are simulated (random) for demonstration purposes without requiring model files.

### Production App (Real Inference)

```bash
cd src
streamlit run deployment_app_production.py
```

The production version loads the trained `rf_model.pkl`, `scaler.pkl`, and `feature_names.pkl` for real predictions. It supports single and batch (CSV upload) predictions with confidence scores.

> **Note:** Model `.pkl` files are excluded from this repository due to size. To use the production app, train the model using the notebook and the `.pkl` files will be generated in the working directory.

---

## Tech Stack

| Category | Technology |
|----------|-----------|
| **Language** | Python 3.10+ |
| **Data Manipulation** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **Preprocessing** | scikit-learn (LabelEncoder, RobustScaler, train_test_split) |
| **Balancing** | imbalanced-learn (SMOTETomek) |
| **Classical ML** | scikit-learn (KNN, NB, LR, DT, RF, SVM, Extra Trees) |
| **Gradient Boosting** | XGBoost, LightGBM, CatBoost |
| **Hyperparameter Tuning** | scikit-learn (GridSearchCV, RandomizedSearchCV) |
| **Deployment** | Streamlit |
| **Environments** | Google Colab, Jupyter Notebook |

---

## Getting Started

### Prerequisites

- Python 3.8+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/aliisnetalive/online-shoppers-intention-ml.git
cd online-shoppers-intention-ml

# Install dependencies
pip install -r requirements.txt
```

### Running the Notebook

Open `notebook/final.ipynb` in Jupyter Notebook or Google Colab and run all cells. The dataset is in `data/online_shoppers_intention.csv`.

### Running the Streamlit App

```bash
# Demo version (no model files needed)
cd src
streamlit run deployment_app.py

# Production version (requires trained model .pkl files)
cd src
streamlit run deployment_app_production.py
```

---

## Key Findings

- **PageValues** is the single most predictive feature for purchase intent — sessions with higher page values are far more likely to convert.
- **BounceRates and ExitRates** are strong negative predictors; high bounce/exit rates strongly correlate with non-purchase.
- **Returning visitors** constitute the majority of traffic but have a lower per-session conversion rate than new visitors.
- **Weekend sessions** show a slightly higher purchase rate than weekday sessions.
- **November** has the highest purchase volume, likely driven by seasonal shopping events.
- The **LightGBM (Tuned)** model achieves the best F1-Score (0.9333), while **Random Forest (Tuned)** provides the best balance of interpretability and performance for production deployment.

---

## References

- [Online Shoppers Intention Dataset — UCI](https://archive.ics.uci.edu/ml/datasets/Online+Shoppers+Purchasing+Intention+Dataset)
- [SMOTE: Synthetic Minority Over-sampling Technique](https://arxiv.org/abs/1106.1813) — Chawla et al., 2002
- [SMOTETomek: Combining SMOTE and Tomek Links](https://imbalanced-learn.org/stable/references/combine.html)
- [scikit-learn Documentation](https://scikit-learn.org/stable/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [LightGBM Documentation](https://lightgbm.readthedocs.io/)
- [CatBoost Documentation](https://catboost.ai/)

---

## License

This project is open source and available for educational and personal use.
