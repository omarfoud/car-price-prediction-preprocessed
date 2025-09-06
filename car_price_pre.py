import pandas as pd
import numpy as np
import io
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Load the dataset
df = pd.read_csv('CarPrice.csv')

print("--- Step 1: Data Cleaning and Feature Engineering ---")

# Drop the car_ID column as it's just an index
df = df.drop('car_ID', axis=1)

# Extract brand name from CarName
df['brand'] = df['CarName'].apply(lambda x: x.split(' ')[0])

# Clean up brand names with typos or variations
brand_corrections = {
    'maxda': 'mazda',
    'porcshce': 'porsche',
    'toyouta': 'toyota',
    'vokswagen': 'volkswagen',
    'vw': 'volkswagen',
    'Nissan': 'nissan'
}
df['brand'] = df['brand'].replace(brand_corrections)

# Map text numbers to integers for 'doornumber' and 'cylindernumber'
num_map = {
    'two': 2, 'three': 3, 'four': 4, 'five': 5, 
    'six': 6, 'eight': 8, 'twelve': 12
}
df['doornumber'] = df['doornumber'].map(num_map)
df['cylindernumber'] = df['cylindernumber'].map(num_map)

# Drop the original CarName column
df = df.drop('CarName', axis=1)

print("Data after cleaning and adding 'brand' column:")
print(df.head())
print("\nUnique car brands found:", df['brand'].unique())


# 3. Preprocessing
print("\n--- Step 2: Preprocessing ---")
# Separate features (X) and target (y)
X = df.drop('price', axis=1)
y = df['price']

# Identify categorical and numerical columns
categorical_cols = X.select_dtypes(include=['object']).columns
numerical_cols = X.select_dtypes(include=np.number).columns

print("\nCategorical columns:", list(categorical_cols))
print("Numerical columns:", list(numerical_cols))

# Apply one-hot encoding to categorical features
X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
print("\nShape of feature data after one-hot encoding:", X.shape)

# 4. Train/Test Split
# Split data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Scaling Numerical Features
# It's important to fit the scaler ONLY on the training data to avoid data leakage
scaler = StandardScaler()
X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])

print("\nData has been split and scaled.")

# 6. Model Training
print("\n--- Step 3: Model Training ---")
# Initialize the RandomForestRegressor
# n_estimators=100 means it will build 100 decision trees
# random_state=42 ensures we get the same result every time we run the code
model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)

# Train the model on the training data
model.fit(X_train, y_train)
print("Random Forest Regressor model trained successfully.")

# 7. Model Evaluation
print("\n--- Step 4: Model Evaluation ---")
# Make predictions on the test set
y_pred = model.predict(X_test)

# Calculate performance metrics
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

# Print the results
print("\n--- MODEL PERFORMANCE ON TEST DATA ---")
print(f"R-squared (R²) Score: {r2:.4f}")
print(f"Mean Absolute Error (MAE): ${mae:,.2f}")
print(f"Root Mean Squared Error (RMSE): ${rmse:,.2f}")
print("--------------------------------------")

# Example of comparing a few predictions
print("\n--- Example Predictions vs. Actual Prices ---")
comparison_df = pd.DataFrame({'Actual Price': y_test, 'Predicted Price': y_pred})
comparison_df['Difference'] = comparison_df['Actual Price'] - comparison_df['Predicted Price']
print(comparison_df.head(10).round(2))