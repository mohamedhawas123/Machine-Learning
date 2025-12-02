
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


dataset = pd.read_csv("Position_Salaries.csv")

X = dataset.iloc[:, 1:-1].values
y = dataset.iloc[:, -1].values



y = y.reshape(len(y), 1)

sc_x = StandardScaler()
sc_y = StandardScaler()


X = sc_x.fit_transform(X)
y = sc_y.fir_transform(y)


regressor = SVR(kernel = 'rbf')

regressor.fit_transform(X, y)

sc_y.inverse_transform(regressor.predict(sc_x.transform([[6.5]])), reshape(-1, 1))