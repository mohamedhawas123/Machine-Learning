import numpy as np
import matplotlib.pyplot as plt 
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


dataset = pd.read_csv('Position_Salaries.csv')

X = dataset.iloc[:, 1:-1].values
y =dataset.iloc[:, -1].values


regressor = RandomForestRegressor(n_estimators=10, random_state=41)

regressor.fit(X, y)

te = regressor.predict([[6.5]])
print(te)