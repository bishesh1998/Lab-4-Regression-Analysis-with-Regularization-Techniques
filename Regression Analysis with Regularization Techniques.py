# Lab 4: Regression Analysis with Regularization Techniques
# Name: Bishesh
# Assignment: Lab 4

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Step 1: Data Preparation
diabetes = load_diabetes()
X = diabetes.data
y = diabetes.target
feature_names = diabetes.feature_names

# Step 2: Simple Linear Regression
X_single = X[:, np.newaxis, 2]  # Using BMI feature
X_train, X_test, y_train, y_test = train_test_split(X_single, y, test_size=0.2, random_state=42)
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred = lr.predict(X_test)

print("Simple Linear Regression:")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R²:", r2_score(y_test, y_pred))

plt.scatter(X_test, y_test, color='blue')
plt.plot(X_test, y_pred, color='red')
plt.title("Simple Linear Regression")
plt.xlabel("BMI")
plt.ylabel("Disease Progression")
plt.show()

# Step 3: Multiple Regression
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
mr = LinearRegression()
mr.fit(X_train, y_train)
y_pred = mr.predict(X_test)

print("Multiple Regression:")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R²:", r2_score(y_test, y_pred))

plt.scatter(y_test, y_pred)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Multiple Regression: Actual vs Predicted")
plt.show()

# Step 4: Polynomial Regression
poly = PolynomialFeatures(degree=3)
X_poly = poly.fit_transform(X[:, [2]])  # Using BMI feature
X_train, X_test, y_train, y_test = train_test_split(X_poly, y, test_size=0.2, random_state=42)
pr = LinearRegression()
pr.fit(X_train, y_train)
y_pred = pr.predict(X_test)

print("Polynomial Regression (degree 3):")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R²:", r2_score(y_test, y_pred))

plt.scatter(X[:, 2], y, color='blue')
plt.scatter(X_test[:, 1], y_pred, color='red')
plt.title("Polynomial Regression")
plt.xlabel("BMI")
plt.ylabel("Disease Progression")
plt.show()

# Step 5: Ridge and Lasso Regression
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

ridge = Ridge(alpha=1.0)
ridge.fit(X_train, y_train)
y_ridge = ridge.predict(X_test)

lasso = Lasso(alpha=0.1)
lasso.fit(X_train, y_train)
y_lasso = lasso.predict(X_test)

print("Ridge Regression:")
print("MAE:", mean_absolute_error(y_test, y_ridge))
print("MSE:", mean_squared_error(y_test, y_ridge))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_ridge)))
print("R²:", r2_score(y_test, y_ridge))

print("Lasso Regression:")
print("MAE:", mean_absolute_error(y_test, y_lasso))
print("MSE:", mean_squared_error(y_test, y_lasso))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_lasso)))
print("R²:", r2_score(y_test, y_lasso))

plt.scatter(y_test, y_ridge, color='green', label='Ridge')
plt.scatter(y_test, y_lasso, color='orange', label='Lasso')
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Ridge vs Lasso Regression: Actual vs Predicted")
plt.legend()
plt.show()
