"""
Revenue Prediction using Linear Regression
-------------------------------------------
This program trains a Linear Regression model to predict company revenue 
based on business expenditure data. It includes:
 - Data preprocessing using a pipeline
 - Model training and evaluation
 - Interactive user input for live predictions
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import numpy as np
from tabulate import tabulate


# ----------------------------------------
# 1️⃣ Helper Function: Get Valid Float Input
# ----------------------------------------
def get_valid_float(prompt: str) -> float:
    """Safely read a valid float value from user input."""
    while True:
        try:
            return float(input(prompt))
        except ValueError:
            print("❌ Invalid input. Please enter a numeric value.\n")


# ----------------------------------------
# 2️⃣ Data Loading Function
# ----------------------------------------
def load_data():
    """Simulate company dataset (or replace with CSV if available)."""
    data = {
        "Marketing_Spend": [120000, 150000, 300000, 50000, 180000],
        "R&D_Spend": [200000, 220000, 500000, 100000, 250000],
        "Administration_Costs": [120000, 130000, 150000, 90000, 110000],
        "Number_of_Employees": [200, 220, 300, 150, 250],
        "Region": ["North America", "Europe", "Asia", "Europe", "Asia"],
        "Revenue": [400000, 450000, 800000, 200000, 500000]
    }
    return pd.DataFrame(data)


# ----------------------------------------
# 3️⃣ Model Training Function
# ----------------------------------------
def train_model(X, y, preprocessor):
    """
    Train Linear Regression model using sklearn pipeline.
    """
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", LinearRegression())
    ])
    pipeline.fit(X, y)
    return pipeline


# ----------------------------------------
# 4️⃣ Model Evaluation Function
# ----------------------------------------
def evaluate_model(model, X_test, y_test):
    """Evaluate trained model performance and print metrics."""
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print("\n📊 Model Evaluation Metrics:")
    metrics = [
        ["Mean Absolute Error (MAE)", f"{mae:,.2f}"],
        ["Root Mean Squared Error (RMSE)", f"{rmse:,.2f}"],
        ["R² Score", f"{r2:.3f}"]
    ]
    print(tabulate(metrics, headers=["Metric", "Value"], tablefmt="fancy_grid"))

    return mae, rmse, r2


# ----------------------------------------
# 5️⃣ Interactive Prediction Function
# ----------------------------------------
def predict_revenue(model):
    """Collect user input safely and predict company revenue."""
    print("\n🔮 Enter company details to predict revenue:")
    marketing = get_valid_float("  💰 Marketing Spend (₹): ")
    rd = get_valid_float("  🔬 R&D Spend (₹): ")
    admin = get_valid_float("  🧾 Administration Costs (₹): ")
    emp = get_valid_float("  👥 Number of Employees: ")
    region = input("  🌍 Region (North America / Europe / Asia): ").strip()

    # Prepare input as DataFrame
    user_data = pd.DataFrame([{
        "Marketing_Spend": marketing,
        "R&D_Spend": rd,
        "Administration_Costs": admin,
        "Number_of_Employees": emp,
        "Region": region
    }])

    # Predict and display
    predicted_revenue = model.predict(user_data)[0]
    print(f"\n💹 Predicted Company Revenue: ₹ {predicted_revenue:,.2f}\n")


# ----------------------------------------
# 6️⃣ Main Function (Interactive Loop)
# ----------------------------------------
def main():
    print("🚀 Revenue Prediction using Linear Regression")

    # Load data
    df = load_data()
    X = df.drop(columns=["Revenue"])
    y = df["Revenue"]

    # Preprocessing setup
    numeric_features = ["Marketing_Spend", "R&D_Spend", "Administration_Costs", "Number_of_Employees"]
    categorical_features = ["Region"]

    preprocessor = ColumnTransformer(transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(), categorical_features)
    ])

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train model
    model = train_model(X_train, y_train, preprocessor)

    # Evaluate model
    evaluate_model(model, X_test, y_test)

    # Interactive user loop
    while True:
        print("\n👉 Type 'predict' to make a prediction or 'exit' to quit.")
        choice = input("Your choice: ").strip().lower()

        if choice in ["exit", "q"]:
            print("\n👋 Exiting program. Have a great day!\n")
            break
        elif choice == "predict":
            predict_revenue(model)
        else:
            print("⚠️ Invalid input. Please type 'predict' or 'exit' only.\n")


# ----------------------------------------
# 7️⃣ Entry Point
# ----------------------------------------
if __name__ == "__main__":
    main()
