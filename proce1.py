import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder

# Load dataset
df = pd.read_csv("titanic.csv")

# Drop target column to get X
X_df = df.drop('Survived', axis=1)

# Define categorical columns by name
categorical_columns = ['Sex', 'Embarked']  # adjust as needed

# Get correct indexes based on dropped dataframe
categorical_indexes = [X_df.columns.get_loc(col) for col in categorical_columns]

# Set up ColumnTransformer
column_transformer = ColumnTransformer(
    transformers=[('encoder', OneHotEncoder(), categorical_indexes)],
    remainder='passthrough'
)

# Apply transformation
X = column_transformer.fit_transform(X_df)

# Encode target
y = LabelEncoder().fit_transform(df['Survived'])

# Done
print("✅ X shape:", X.shape)
print("✅ y shape:", y.shape)
