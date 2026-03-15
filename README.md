
# titanic-predicting-solo-vs-group-travel

## Project Objective

Build an end-to-end machine learning pipeline that predicts whether a passenger was traveling alone or with family, while demonstrating best practices for:
- experiment tracking with MLflow
- reproducible ML workflows

Although the Titanic dataset is used for demonstration, the pipeline is designed to be reusable for any tabular binary classification problem.

## Business Question

Can we predict whether a passenger was traveling alone using demographic and ticket information?

## Tools Used

- Python
- Pandas / NumPy – data processing
- Scikit-learn – modeling pipelines
- MLflow – experiment tracking

## Target Definition

The Titanic dataset does not include a direct column indicating whether a passenger traveled alone. Therefore, IsAlone is derived from SibSP (number of silbings/spouse aboard) and Parch (number of parents/children aboard)
- IsAlone = 1 if (SibSp + Parch == 0)
- IsAlone = 0 if (SibSp + Parch > 0)

## Data Source
https://www.kaggle.com/c/titanic/data

## Models Used
- Logistic Regression (baseline model)
- Random Forest
- Gradient Boosting


## Evaluation Metrics

Primary metric: F1 Score

- Supporting metrics:
    - Precision
    - Recall
    - ROC-AUC

## Key Learning Outcomes

This project demonstrates how to:

- structure ML projects for reproducibility
- compare models with experiment tracking
- design workflows that scale beyond a single dataset