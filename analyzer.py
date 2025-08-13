import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib

# Load expense dataset (assuming a new file 'expenses.csv')
# This dataset should contain a mix of categorical features and a numerical target 'amount'
df = pd.read_csv("expenses.csv")

# Data Preprocessing
# Convert 'date' column to datetime and extract useful features
df['date'] = pd.to_datetime(df['date'])
df['month'] = df['date'].dt.month
df['day_of_week'] = df['date'].dt.dayofweek
df.drop('date', axis=1, inplace=True) # Drop original date column

# Drop rows with missing values
df.dropna(inplace=True)

# Encode categorical variables
label_encoders = {}
categorical_cols = ['category', 'description', 'payment_method'] # Example columns from a hypothetical dataset

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

# Define features and target
X = df.drop(['amount'], axis=1) # Features are all columns except 'amount'
y = df['amount'] # Target is the expense amount

# Standardize numeric features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Train a regression model (since we are predicting a numerical value)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
print(f"RMSE: {rmse:.2f}")
print(f"R-squared: {r2:.2f}")

# Save model and preprocessor
joblib.dump(model, "expense_prediction_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(label_encoders, "label_encoders.pkl")

print("✅ Expense model and encoders saved.")