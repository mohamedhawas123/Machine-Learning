import numpy as np
import matplotlib.pyplot as plt 
import pandas as pd  
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression


dataset = pd.read_csv("Salary_Data.csv")

X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, -1].values


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

regressor = LinearRegression()
regressor.fit(X_train, y_train)
y_pred = regressor.predict(X_test)


b1 = regressor.coef_[0]
b0 = regressor.intercept_

print(f"Regression equation: y = {b0:.2f} + {b1:.2f} * x")


plt.scatter(X_train, y_train, color="red")
plt.plot(X_train,regressor.predict(X_train), color="blue" )
plt.title("salary Vs Experice")
plt.xlabel("Years Of Experience")
plt.ylabel("Salary")
plt.show()

experience = np.array([[12]])
predicted_salary = regressor.predict(experience)
print(f"Predicted salary for 12 years of experience: ${predicted_salary[0]:,.2f}")
