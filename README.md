# Telco Customer Churn Analysis

Machine learning pipeline for predicting customer churn on the IBM Telco Customer Churn dataset (`WA_Fn-UseC_-Telco-Customer-Churn.csv`).

## Repository Structure
- `data/raw/` — Raw input dataset
- `data/processed/` — Stratified 80/20 train/test splits, scaled features, and SMOTE-balanced training sets
- `models/` — Saved trained models (`.pkl`)
- `notebooks/`
  - `01_data_cleaning_and_eda.ipynb` — Data cleaning, exploratory data analysis, churn visualizations, and initial 80/20 stratified split
  - `preprocessing_and_smote.ipynb` — Z-score scaling (`StandardScaler`) and training-set-only SMOTE oversampling
  - `model_training_and_evaluation.ipynb` — Logistic Regression baseline, Tuned Random Forest, and Tuned Gradient Boosting (`GridSearchCV` with 5-fold cross-validation), ROC curves, confusion matrices, model comparison, and false-negative error analysis
  - `model_interpretability_shap.ipynb` — Random Forest feature importance and global/local SHAP interpretability

## How to Run
1. Clone the repository and open a terminal in the project root:
   git clone [https://github.com/bmendezc/telco-customer-churn-analysis.git](https://github.com/bmendezc/telco-customer-churn-analysis.git)
   cd telco-customer-churn-analysis
2. Create and activate a virtual environment, then install dependencies:
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
3. Launch Jupyter and execute the notebooks in above order.