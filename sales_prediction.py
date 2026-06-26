# ==============================
# SALES PREDICTION USING PYTHON
# ==============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ------------------------------
# 1. Load Dataset
# ------------------------------

df = pd.read_csv("Advertising.csv")

print("\n===== FIRST 5 RECORDS =====")
print(df.head())

print("\n===== DATASET INFO =====")
print(df.info())

# ------------------------------
# 2. Data Cleaning
# ------------------------------

df.drop(columns=['Unnamed: 0'], inplace=True, errors='ignore')

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

# ------------------------------
# 3. Dataset Statistics
# ------------------------------

print("\n===== DESCRIPTIVE STATISTICS =====")
print(df.describe())

# ------------------------------
# 4. Correlation Heatmap
# ------------------------------

plt.figure(figsize=(8, 5))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# ------------------------------
# 5. Feature Selection
# ------------------------------

X = df[['TV', 'Radio', 'Newspaper']]
y = df['Sales']

# ------------------------------
# 6. Train-Test Split
# ------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# ------------------------------
# 7. Train Model
# ------------------------------

model = LinearRegression()
model.fit(X_train, y_train)

# ------------------------------
# 8. Predictions
# ------------------------------

y_pred = model.predict(X_test)

print("\n===== SAMPLE PREDICTIONS =====")
for i in range(10):
    print(f"Actual: {y_test.iloc[i]:.2f}  |  Predicted: {y_pred[i]:.2f}")

# ------------------------------
# 9. Model Evaluation
# ------------------------------

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n===== MODEL PERFORMANCE =====")
print("MAE :", round(mae, 2))
print("MSE :", round(mse, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 2))

# ------------------------------
# 10. Actual vs Predicted Graph
# ------------------------------

plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.grid(True)
plt.show()

# ------------------------------
# 11. Advertising Impact Analysis
# ------------------------------

impact = pd.DataFrame(
    model.coef_,
    index=['TV', 'Radio', 'Newspaper'],
    columns=['Impact']
)

print("\n===== ADVERTISING IMPACT =====")
print(impact)

# ------------------------------
# 12. Future Sales Prediction
# ------------------------------

print("\n===== FUTURE SALES PREDICTION =====")

tv = float(input("Enter TV Advertising Spend: "))
radio = float(input("Enter Radio Advertising Spend: "))
newspaper = float(input("Enter Newspaper Advertising Spend: "))

future_sales = model.predict([[tv, radio, newspaper]])

print("\nPredicted Future Sales =", round(future_sales[0], 2))

# ------------------------------
# 13. Conclusion
# ------------------------------

print("\n===== PROJECT COMPLETED SUCCESSFULLY =====")
print("Sales Prediction Model Built Using Linear Regression")