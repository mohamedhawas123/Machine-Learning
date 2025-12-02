# import numpy as np 
# import matplotlib.pyplot as plt 
# import pandas as pd 
# from sklearn.model_selection import train_test_split
# from sklearn.compose import ColumnTransformer
# from sklearn.preprocessing import OneHotEncoder
# from sklearn.linear_model import LinearRegression


# dataset = pd.read_csv("50_Startups.csv")

# X = dataset.drop("Profit", axis=1).values
# y = dataset['Profit'].values


# ct = ColumnTransformer(transformers=[('encoder', OneHotEncoder(), [3] )], remainder='passthrough')


# X = np.array(ct.fit_transform(X))


# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# regressor = LinearRegression()

# regressor.fit(X_train, y_train)

# y_pred = regressor.predict(X_test)

# np.set_printoptions(precision=2)
# print(np.concatenate((y_pred.reshape(len(y_pred), 1)), axis=1))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import statsmodels.api as sm

# Load dataset
dataset = pd.read_csv("50_Startups.csv")

# Separate features and target
X = dataset.drop("Profit", axis=1)
y = dataset['Profit'].values

# OneHotEncode the 'State' column (assumed at index 3)
ct = ColumnTransformer(transformers=[('encoder', OneHotEncoder(), ['State'])], remainder='passthrough')
X = np.array(ct.fit_transform(X), dtype=float)

# Add intercept term (column of 1s)
X = np.append(arr=np.ones((X.shape[0], 1)).astype(int), values=X, axis=1)

# Perform Backward Elimination
X_opt = X.copy()
cols = list(range(X_opt.shape[1]))

while True:
    regressor_OLS = sm.OLS(endog=y, exog=X_opt).fit()
    p_values = regressor_OLS.pvalues
    max_p_val = max(p_values)
    if max_p_val > 0.05:
        max_p_index = np.argmax(p_values)
        print(f"Removing feature at index {cols[max_p_index]} with p-value {max_p_val:.4f}")
        X_opt = np.delete(X_opt, max_p_index, axis=1)
        del cols[max_p_index]
    else:
        break

# Final model summary
print("\nFinal model summary:")
print(regressor_OLS.summary())

# Use only selected features
X = X[:, cols]

# Split into train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train final Linear Regression model
regressor = LinearRegression()
regressor.fit(X_train, y_train)

# Predict
y_pred = regressor.predict(X_test)

# Compare predictions with actual
np.set_printoptions(precision=2)
print("\n[Predicted, Actual]:")
print(np.concatenate((y_pred.reshape(-1, 1), y_test.reshape(-1, 1)), axis=1))
