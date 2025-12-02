import numpy as nm
import pandas as np
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer


dataset = np.read_csv("Data.csv")

print(dataset.isNull().sum())

x = dataset.iloc[:, :-1].values
y =dataset.iloc[:, -1].values

imputer =SimpleImputer(missing_values=nm.nan, strategy='mean')

imputer.fit(x[:, 1:3])
imputer.transform(x[:, 1:3])

x[:, 1:3] = imputer.fit_transform(x[:, 1:3])

