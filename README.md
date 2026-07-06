# Breast Cancer Classification Project

## Project Overview
This project implements a complete machine learning pipeline for binary classification of breast cancer tumors as either Benign or Malignant.

## Dataset
The dataset includes 30 numeric features representing clinical characteristics of cell nuclei.

## Models
Multiple models were trained including Logistic Regression, Decision Trees, Random Forest, Gradient Boosting, and XGBoost.

## Evaluation
The best model was selected based on Accuracy, Precision, Recall, and F1 Score. Detailed metrics can be found in `models/metadata.json`.

## Folder Structure
- `app.py`: Streamlit application.
- `models/`: Contains serialized model and preprocessing artifacts.
- `requirements.txt`: Dependencies.

## How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Run the app: `streamlit run app.py`

## Deployment
Designed for deployment on Streamlit Cloud or local servers.

## Author
Tanmay Gupta
