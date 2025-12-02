import numpy as np 
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score






dataset = pd.read_csv("Social_Network_Ads.csv")

X = dataset.iloc[:, :-1].values 
y = dataset.iloc[:, -1].values


X_train, X_test, y_train, y_test= train_test_split(X, y, test_size=0.25, random_state=0)


sc = StandardScaler()

X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

classifior = LogisticRegression(random_state=0)

classifior.fit(X_train, y_train)


y_pred = classifior.predict(X_test)



cm = confusion_matrix(y_test, y_pred)

print(cm)
acc = accuracy_score(y_test, y_pred)

print(acc)


# X_train: These are the input examples the model learns from.

# y_train: These are the correct answers (labels) for X_train. The model uses them to learn patterns.

# X_test: These are new input examples the model has never seen before.

# y_test: These are the correct answers for X_test, but the model does NOT see them during