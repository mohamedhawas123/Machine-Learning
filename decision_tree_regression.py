import numpy as np
import matplotlib.pyplot as plt 
import pandas as pd   
from sklearn.tree import DecisionTreeRegressor

# Load dataset
dataset = pd.read_csv("Position_Salaries.csv")

# Extract features and target
X = dataset.iloc[:, 1:-1].values   # Assuming column 1 is Level
y = dataset.iloc[:, -1].values     # Last column is Salary

# Fit Decision Tree Regressor
regressor = DecisionTreeRegressor(random_state=0)
regressor.fit(X, y)

# Predict a new result (for example, Level = 6.5)
y_pred = regressor.predict([[6.5]])
print(f"Predicted salary for level 6.5: {y_pred[0]}")

# Visualizing the Decision Tree Regression results (higher resolution)
X_grid = np.arange(min(X), max(X), 0.01)  # High resolution grid
X_grid = X_grid.reshape((len(X_grid), 1))
plt.scatter(X, y, color='red')           # Actual data points
plt.plot(X_grid, regressor.predict(X_grid), color='blue')  # Model predictions
plt.title("Decision Tree Regression")
plt.xlabel("Position Level")
plt.ylabel("Salary")
plt.show()
