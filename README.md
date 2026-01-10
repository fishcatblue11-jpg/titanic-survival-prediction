# titanic-survival-prediction

# Titanic Survival Prediction (Logistic Regression)

## Overview
This project predicts passenger survival probability on the Titanic by using logistic regression.
The purpose is to understand how features such as age, sex, class and so on affect survival.

## Dataset source
Kaggle “Titanic – Machine Learning from Disaster”
Used for educational and portfolio purposes only.
- Target: Survived (0 = No, 1 = Yes)

## Features
- Age
- Fare
- Pclass
- FamilySize
- Embarked (one-hot encoded)
- Sex
- SibSp
- Parch

## Preprocessing
- Train/Test split before preprocessing
- Missing values filled using training data only
- Categorical features encoded with one-hot encoding
- Feature alignment between train and test sets

## Model
- Logistic Regression (scikit-learn)
- max_iter = 500

## Evaluation
- ROC Curve
- AUC score

## Results
- AUC: About 0.88

## Business Perspective
In real-world applications, missing positive cases can be costly.
Therefore, Recall and threshold tuning were emphasized depending on use cases.

## Why the Titanic Dataset
I chose this dataset because it is simple enough to focus on
model evaluation, threshold tuning, and data leakage prevention,
which are essential skills for real-world AI projects.

## Key Learnings
- Data leakage occurs if preprocessing is done before train/test split
- Probability outputs allow flexible threshold tuning depending on business requirements
- Logistic regression coefficients provide interpretability

## How to Run
```bash
pip install -r requirements.txt
python train.py```
