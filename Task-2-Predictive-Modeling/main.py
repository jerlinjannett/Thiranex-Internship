
# ==========================================
# TASK 2: PREDICTIVE MODELING USING ML
# ==========================================

# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("Libraries imported successfully!")

# ==========================================
# STEP 1: LOAD DATASET
# ==========================================

df = pd.read_csv("StudentsPerformance.csv")

print("\nDATASET LOADED SUCCESSFULLY!")

# ==========================================
# STEP 2: DISPLAY FIRST FIVE RECORDS
# ==========================================

print("\nFIRST FIVE RECORDS")
print(df.head())

# ==========================================
# STEP 3: DATASET DIMENSIONS
# ==========================================

print("\nDATASET SHAPE")
print("Number of Rows:", df.shape[0])
print("Number of Columns:", df.shape[1])

# ==========================================
# STEP 4: COLUMN NAMES
# ==========================================

print("\nDATASET COLUMNS")
print(df.columns.tolist())

# ==========================================
# STEP 5: DATASET INFORMATION
# ==========================================

print("\nDATASET INFORMATION")
df.info()

# ==========================================
# STEP 6: STATISTICAL SUMMARY
# ==========================================

print("\nSTATISTICAL SUMMARY")
print(df.describe())

print("\nDATA EXPLORATION COMPLETED!")


# ==========================================
# STEP 7: EXPLORATORY DATA ANALYSIS
# ==========================================

import os

os.makedirs("visualizations", exist_ok=True)

# 1. Mathematics Score Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["math score"], bins=20, kde=True)
plt.title("Mathematics Score Distribution")
plt.savefig("visualizations/math_score_distribution.png")
plt.close()


# 2. Comparison of Three Scores
plt.figure(figsize=(8, 5))

for column in ["math score", "reading score", "writing score"]:
    sns.histplot(df[column], kde=True, label=column, alpha=0.3)

plt.title("Comparison of Student Scores")
plt.legend()
plt.savefig("visualizations/score_comparison.png")
plt.close()


# 3. Gender-wise Performance
plt.figure(figsize=(8, 5))
sns.boxplot(x="gender", y="math score", data=df)
plt.title("Gender-wise Mathematics Performance")
plt.savefig("visualizations/gender_math_performance.png")
plt.close()


# 4. Test Preparation Performance
plt.figure(figsize=(8, 5))
sns.boxplot(x="test preparation course", y="math score", data=df)
plt.title("Test Preparation vs Mathematics Score")
plt.savefig("visualizations/test_preparation_performance.png")
plt.close()


# 5. Correlation Heatmap
plt.figure(figsize=(8, 5))

correlation = df[
    ["math score", "reading score", "writing score"]
].corr()

sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Between Student Scores")
plt.savefig("visualizations/correlation_heatmap.png")
plt.close()


print("\nEDA COMPLETED SUCCESSFULLY!")
print("Five visualization files generated.")

print("\nGenerated Files:")
for file in os.listdir("visualizations"):
    print(file)


# ==========================================
# STEP 8: DATA PREPROCESSING
# ==========================================

print("\n========== DATA PREPROCESSING ==========")

# 1. Check missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

# 2. Check duplicate records
print("\nDUPLICATE RECORDS:")
print(df.duplicated().sum())

# Remove duplicates if present
df = df.drop_duplicates()

# 3. Separate input features and target variable

X = df.drop("math score", axis=1)

y = df["math score"]

print("\nINPUT FEATURES:")
print(X.head())

print("\nTARGET VARIABLE:")
print(y.head())

# 4. Convert categorical variables into numerical values

X = pd.get_dummies(X, drop_first=True, dtype=int)

print("\nENCODED INPUT FEATURES:")
print(X.head())

# 5. Check final dataset

print("\nFINAL INPUT SHAPE:", X.shape)
print("FINAL TARGET SHAPE:", y.shape)

print("\nDATA PREPROCESSING COMPLETED!")


# ==========================================
# STEP 9: TRAIN-TEST SPLIT
# ==========================================

from sklearn.model_selection import train_test_split

# Split dataset into training and testing data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Display dataset sizes

print("\n========== TRAIN-TEST SPLIT ==========")

print("Training Input Shape:", X_train.shape)
print("Testing Input Shape:", X_test.shape)

print("Training Target Shape:", y_train.shape)
print("Testing Target Shape:", y_test.shape)

print("\nTRAIN-TEST SPLIT COMPLETED!")


# ==========================================
# STEP 10: LINEAR REGRESSION MODEL
# ==========================================

from sklearn.linear_model import LinearRegression

print("\n========== LINEAR REGRESSION ==========")

# Create Linear Regression model
lr_model = LinearRegression()

# Train the model
lr_model.fit(X_train, y_train)

print("Linear Regression Model Trained Successfully!")

# Make predictions
lr_predictions = lr_model.predict(X_test)

# Display actual and predicted values
comparison = pd.DataFrame({
    "Actual Math Score": y_test.values[:10],
    "Predicted Math Score": lr_predictions[:10]
})

print("\nACTUAL VS PREDICTED VALUES:")
print(comparison.round(2))


# ==========================================
# STEP 11: DECISION TREE REGRESSION
# ==========================================

from sklearn.tree import DecisionTreeRegressor

print("\n========== DECISION TREE REGRESSION ==========")

# Create Decision Tree model
dt_model = DecisionTreeRegressor(
    max_depth=5,
    random_state=42
)

# Train the model
dt_model.fit(X_train, y_train)

print("Decision Tree Model Trained Successfully!")

# Make predictions
dt_predictions = dt_model.predict(X_test)

# Display actual and predicted values
dt_comparison = pd.DataFrame({
    "Actual Math Score": y_test.values[:10],
    "Predicted Math Score": dt_predictions[:10]
})

print("\nACTUAL VS PREDICTED VALUES:")
print(dt_comparison.round(2))


# ==========================================
# STEP 12: RANDOM FOREST REGRESSION
# ==========================================

from sklearn.ensemble import RandomForestRegressor

print("\n========== RANDOM FOREST REGRESSION ==========")

# Create Random Forest model
rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=5,
    random_state=42
)

# Train the model
rf_model.fit(X_train, y_train)

print("Random Forest Model Trained Successfully!")

# Make predictions
rf_predictions = rf_model.predict(X_test)

# Display actual and predicted values
rf_comparison = pd.DataFrame({
    "Actual Math Score": y_test.values[:10],
    "Predicted Math Score": rf_predictions[:10]
})

print("\nACTUAL VS PREDICTED VALUES:")
print(rf_comparison.round(2))


# ==========================================
# STEP 13: MODEL EVALUATION
# ==========================================

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import numpy as np

print("\n========== MODEL EVALUATION ==========")

# Function to evaluate models
def evaluate_model(actual, predicted, model_name):

    mae = mean_absolute_error(actual, predicted)

    mse = mean_squared_error(actual, predicted)

    rmse = np.sqrt(mse)

    r2 = r2_score(actual, predicted)

    return {
        "Model": model_name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2
    }


# Evaluate all three models
results = []

results.append(
    evaluate_model(y_test, lr_predictions, "Linear Regression")
)

results.append(
    evaluate_model(y_test, dt_predictions, "Decision Tree")
)

results.append(
    evaluate_model(y_test, rf_predictions, "Random Forest")
)


# Create comparison table
results_df = pd.DataFrame(results)

print("\nMODEL PERFORMANCE COMPARISON:")
print(results_df.round(4).to_string(index=False))


# Identify best model based on R2 Score
best_model = results_df.loc[
    results_df["R2 Score"].idxmax()
]

print("\nBEST PERFORMING MODEL:")
print(best_model["Model"])

print("\nMODEL EVALUATION COMPLETED!")


# STEP 10: MODEL PERFORMANCE VISUALIZATION

print("\n========== MODEL PERFORMANCE VISUALIZATION ==========")

# Actual vs Predicted Scores
plt.figure(figsize=(9, 6))

plt.scatter(y_test, lr_predictions, alpha=0.6, label="Linear Regression")
plt.scatter(y_test, dt_predictions, alpha=0.6, label="Decision Tree")
plt.scatter(y_test, rf_predictions, alpha=0.6, label="Random Forest")

min_value = min(y_test.min(), lr_predictions.min(),
                dt_predictions.min(), rf_predictions.min())

max_value = max(y_test.max(), lr_predictions.max(),
                dt_predictions.max(), rf_predictions.max())

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    linestyle="--",
    label="Perfect Prediction"
)

plt.xlabel("Actual Math Score")
plt.ylabel("Predicted Math Score")
plt.title("Actual vs Predicted Mathematics Scores")
plt.legend()
plt.tight_layout()

plt.savefig("visualizations/actual_vs_predicted.png", dpi=300)
plt.close()


# MAE and RMSE Comparison
metrics_plot = results_df.set_index("Model")[["MAE", "RMSE"]]

metrics_plot.plot(kind="bar", figsize=(9, 5))

plt.title("MAE and RMSE Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Error")
plt.xticks(rotation=0)
plt.legend()
plt.tight_layout()

plt.savefig("visualizations/error_comparison.png", dpi=300)
plt.close()


# R2 Score Comparison
plt.figure(figsize=(9, 5))

sns.barplot(
    data=results_df,
    x="Model",
    y="R2 Score"
)

plt.title("R2 Score Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("R2 Score")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("visualizations/r2_score_comparison.png", dpi=300)
plt.close()


print("\nVISUALIZATION COMPLETED SUCCESSFULLY!")

print("\nGENERATED GRAPH FILES:")
for file in os.listdir("visualizations"):
    print(file)


# STEP 11: SAVE THE BEST MODEL

import joblib
import os

print("\n========== SAVING BEST MODEL ==========")

# Save the Linear Regression model
joblib.dump(lr_model, "best_student_performance_model.pkl")

# Save the feature column names
joblib.dump(X.columns.tolist(), "model_features.pkl")

print("Best model saved successfully!")
print("Model: Linear Regression")
print("Files created:")
print("1. best_student_performance_model.pkl")
print("2. model_features.pkl")
