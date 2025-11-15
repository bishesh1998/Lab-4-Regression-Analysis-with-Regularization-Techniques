# Lab-4-Regression-Analysis-with-Regularization-Techniques
Lab 4: Regression Analysis with Regularization Techniques

#Purpose

The purpose of this lab was to investigate regression models and regularization techniques using the Diabetes dataset to predict disease progression based on health features. The following are key insights we got from the analysis. 

# Results

# Simple Linear Regression (BMI only)

MAE = 52.26, 

MSE = 4061.83, 

RMSE = 63.73, 

R² = 0.23. 

This model had a weak predictive power.

# Multiple Regression (all features)

MAE = 42.79, 

MSE = 2900.19, 

RMSE = 53.85, 

R² = 0.45. 

This model that incorporates all features improved prediction power because it has higher R2 than the previous one. 

# Polynomial Regression (degree 3, BMI only)

MAE = 52.18, 

MSE = 4064.44, 

RMSE = 63.75, 

R² = 0.23. 

The model with high-degree polynomial does not improve single-feature prediction.

# Ridge Regression (alpha=1.0)

MAE = 46.14, 

MSE = 3077.42, 

RMSE = 55.47, 

R² = 0.42. 

The results above indicate that regularization reduces overfitting slightly.

# Lasso Regression (alpha=0.1)

MAE = 42.85, 

MSE = 2798.19, 

RMSE = 52.90, 

R² = 0.47. 

This model achieved best performance due to feature selection and regularization.

# Challenges

Selecting BMI for single-feature models highlighted limitations of using one predictor. Polynomial regression showed overfitting risks when limited features are used. Regularization techniques helped manage multicollinearity and improved prediction accuracy.
