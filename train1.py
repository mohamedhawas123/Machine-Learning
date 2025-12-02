import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

# 1. Load dataset
df = pd.read_csv('Data.csv')

# 2. Handle missing values
df.fillna(df.mean(numeric_only=True), inplace=True)

# 3. Separate features and target
X_df = df.drop('target_column', axis=1)
y = df['target_column']  # replace with actual name

# 4. One-hot encode categorical columns
categorical_columns = ['Sex', 'Embarked']  # update as needed
column_transformer = ColumnTransformer(
    transformers=[('encoder', OneHotEncoder(), categorical_columns)],
    remainder='passthrough'
)

X = column_transformer.fit_transform(X_df)

# 5. Split
x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Scale
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)
