import numpy as np 
import matplotlib.pyplot as plt 
import pandas as pd 
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

# Load dataset
dataset = pd.read_csv("Position_Salaries.csv")

# Extract features and target variable
X = dataset.iloc[:, 1:-1].values
y = dataset.iloc[:, -1].values

# Linear regression model
lin_reg = LinearRegression()
lin_reg.fit(X, y)

# Polynomial regression model (degree 2)
poly_reg = PolynomialFeatures(degree=2)
X_poly = poly_reg.fit_transform(X)

lin_reg_2 = LinearRegression()
lin_reg_2.fit(X_poly, y)

# Visualization of Linear Regression
# plt.scatter(X, y, color="red")
# plt.plot(X, lin_reg_2.predict(X_poly), color="blue")

# plt.title('Truth or Bluff (Linear Regression)')
# plt.xlabel("Position Level")
# plt.ylabel("Salary")

# plt.show()

# lin_reg.predict([[6.5]])
pred = lin_reg_2.predict(poly_reg.fit_transform([[6.5]]))
print(pred)

