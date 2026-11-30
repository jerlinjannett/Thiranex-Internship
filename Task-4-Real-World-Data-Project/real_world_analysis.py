
# Real-World Financial Data Analysis
# Credit Card Fraud Detection

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv("dataset/creditcard.csv")

print("DATASET LOADED SUCCESSFULLY!")

print("\nFIRST 5 ROWS:")
print(df.head())


# STEP 5: DATASET INFORMATION

print("\nDATASET SHAPE:")
print(df.shape)

print("\nTOTAL ROWS:")
print(df.shape[0])

print("\nTOTAL COLUMNS:")
print(df.shape[1])

print("\nCOLUMN NAMES:")
print(df.columns.tolist())

print("\nDATA TYPES:")
print(df.dtypes)

print("\nDATASET INFORMATION:")
df.info()

print("\nSTATISTICAL SUMMARY:")
print(df.describe())


# STEP 6: DATA QUALITY CHECK

print("\nMISSING VALUES IN EACH COLUMN:")
print(df.isnull().sum())

print("\nTOTAL MISSING VALUES:")
print(df.isnull().sum().sum())

print("\nTOTAL DUPLICATE RECORDS:")
print(df.duplicated().sum())

print("\nDATASET QUALITY CHECK COMPLETED!")


# STEP 7: DATA CLEANING

print("\nSTARTING DATA CLEANING...")

# Check missing values
print("\nMissing values before cleaning:")
print(df.isnull().sum().sum())

# Remove duplicate records
df = df.drop_duplicates()

# Handle missing values if any exist
df = df.dropna()

# Check missing values after cleaning
print("\nMissing values after cleaning:")
print(df.isnull().sum().sum())

# Check duplicate records after cleaning
print("\nDuplicates after cleaning:")
print(df.duplicated().sum())

# Display cleaned dataset shape
print("\nCLEANED DATASET SHAPE:")
print(df.shape)

# Save cleaned dataset
df.to_csv("outputs/cleaned_creditcard.csv", index=False)

print("\nCLEANED DATASET SAVED SUCCESSFULLY!")


# STEP 8: FRAUD AND LEGITIMATE TRANSACTION ANALYSIS

print("\nTRANSACTION CLASS DISTRIBUTION:")

class_counts = df["Class"].value_counts()

print(class_counts)

print("\nLEGITIMATE TRANSACTIONS:")
print(class_counts.get(0, 0))

print("\nFRAUDULENT TRANSACTIONS:")
print(class_counts.get(1, 0))

# Calculate transaction percentages
print("\nTRANSACTION PERCENTAGES:")

class_percentages = df["Class"].value_counts(normalize=True) * 100

print(class_percentages)

print("\nFRAUD ANALYSIS COMPLETED!")


# STEP 9: TRANSACTION CLASS VISUALIZATION

plt.figure(figsize=(8, 5))

sns.countplot(x="Class", data=df)

plt.title("Legitimate vs Fraudulent Transactions")
plt.xlabel("Transaction Class (0 = Legitimate, 1 = Fraud)")
plt.ylabel("Number of Transactions")

plt.xticks([0, 1], ["Legitimate", "Fraudulent"])

plt.tight_layout()

plt.savefig("outputs/transaction_distribution.png")

plt.show()

print("\nTRANSACTION DISTRIBUTION CHART SAVED SUCCESSFULLY!")


# STEP 10: TRANSACTION AMOUNT ANALYSIS

print("\nTRANSACTION AMOUNT ANALYSIS")

print("\nOverall Average Amount:")
print(df["Amount"].mean())

print("\nMaximum Transaction Amount:")
print(df["Amount"].max())

print("\nMinimum Transaction Amount:")
print(df["Amount"].min())

print("\nAverage Legitimate Transaction Amount:")
print(df[df["Class"] == 0]["Amount"].mean())

print("\nAverage Fraudulent Transaction Amount:")
print(df[df["Class"] == 1]["Amount"].mean())

# Group transactions by class
amount_analysis = df.groupby("Class")["Amount"].agg(
    ["mean", "min", "max", "median"]
)

print("\nAMOUNT COMPARISON:")
print(amount_analysis)

print("\nTRANSACTION AMOUNT ANALYSIS COMPLETED!")


# STEP 11: TRANSACTION AMOUNT BOXPLOT

plt.figure(figsize=(8, 5))

sns.boxplot(x="Class", y="Amount", data=df)

plt.title("Transaction Amount Comparison")
plt.xlabel("Transaction Class (0 = Legitimate, 1 = Fraud)")
plt.ylabel("Transaction Amount")

plt.xticks([0, 1], ["Legitimate", "Fraudulent"])

plt.tight_layout()

plt.savefig("outputs/transaction_amount_boxplot.png")

plt.show()

print("\nTRANSACTION AMOUNT BOXPLOT SAVED SUCCESSFULLY!")


# STEP 12: TRANSACTION TIME ANALYSIS

print("\nTRANSACTION TIME ANALYSIS")

# Convert seconds into hours
df["Transaction_Hour"] = (df["Time"] // 3600) % 24

# Average transaction hour by class
print("\nAVERAGE TRANSACTION HOUR:")

print(
    df.groupby("Class")["Transaction_Hour"].mean()
)

# Count transactions by hour
hourly_transactions = df.groupby(
    ["Transaction_Hour", "Class"]
).size().unstack(fill_value=0)

print("\nHOURLY TRANSACTION COUNTS:")
print(hourly_transactions)

print("\nTRANSACTION TIME ANALYSIS COMPLETED!")


# STEP 13: HOURLY TRANSACTION VISUALIZATION

hourly_transactions = df.groupby(
    ["Transaction_Hour", "Class"]
).size().unstack(fill_value=0)

plt.figure(figsize=(10, 5))

plt.plot(
    hourly_transactions.index,
    hourly_transactions[0],
    label="Legitimate Transactions",
    marker="o"
)

plt.plot(
    hourly_transactions.index,
    hourly_transactions[1],
    label="Fraudulent Transactions",
    marker="o"
)

plt.title("Hourly Transaction Activity")
plt.xlabel("Transaction Hour")
plt.ylabel("Number of Transactions")

plt.xticks(range(24))
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig("outputs/hourly_transaction_analysis.png")

plt.show()

print("\nHOURLY TRANSACTION CHART SAVED SUCCESSFULLY!")


# STEP 14: CORRELATION ANALYSIS

print("\nCORRELATION ANALYSIS")

# Calculate correlation between numerical columns
correlation_matrix = df.corr(numeric_only=True)

# Display correlation with fraud class
print("\nCORRELATION WITH FRAUD CLASS:")

fraud_correlation = correlation_matrix["Class"].sort_values(
    ascending=False
)

print(fraud_correlation)

# Display correlation matrix
print("\nCORRELATION MATRIX:")
print(correlation_matrix)

print("\nCORRELATION ANALYSIS COMPLETED!")


# STEP 15: CORRELATION HEATMAP

plt.figure(figsize=(18, 12))

correlation_matrix = df.corr(numeric_only=True)

sns.heatmap(
    correlation_matrix,
    cmap="coolwarm",
    annot=False,
    linewidths=0.3
)

plt.title("Correlation Heatmap of Credit Card Transactions")

plt.tight_layout()

plt.savefig("outputs/correlation_heatmap.png")

plt.show()

print("\nCORRELATION HEATMAP SAVED SUCCESSFULLY!")


# STEP 16: ADVANCED FRAUD PATTERN ANALYSIS

print("\nADVANCED FRAUD PATTERN ANALYSIS")

# Calculate correlation with fraud class
fraud_correlation = df.corr(numeric_only=True)["Class"]

# Remove Class itself
fraud_correlation = fraud_correlation.drop("Class")

# Top 5 positively correlated features
top_positive = fraud_correlation.sort_values(
    ascending=False
).head(5)

print("\nTOP 5 POSITIVELY CORRELATED FEATURES:")
print(top_positive)

# Top 5 negatively correlated features
top_negative = fraud_correlation.sort_values(
    ascending=True
).head(5)

print("\nTOP 5 NEGATIVELY CORRELATED FEATURES:")
print(top_negative)

# Compare feature averages by transaction class
feature_comparison = df.groupby("Class").mean(numeric_only=True)

print("\nAVERAGE FEATURE VALUES:")
print(feature_comparison)

print("\nADVANCED FRAUD PATTERN ANALYSIS COMPLETED!")


# STEP 17: TOP FRAUD-RELATED FEATURES VISUALIZATION

fraud_correlation = df.corr(numeric_only=True)["Class"].drop("Class")

# Select top positive and negative features
top_features = pd.concat([
    fraud_correlation.nlargest(5),
    fraud_correlation.nsmallest(5)
]).sort_values()

plt.figure(figsize=(10, 6))

top_features.plot(kind="barh")

plt.title("Top 10 Features Correlated with Credit Card Fraud")
plt.xlabel("Correlation with Fraud Class")
plt.ylabel("Features")

plt.axvline(x=0, linestyle="--")

plt.tight_layout()

plt.savefig("outputs/top_fraud_features.png")

plt.show()

print("\nTOP FRAUD FEATURES CHART SAVED SUCCESSFULLY!")


# STEP 18: TRAIN-TEST SPLIT

from sklearn.model_selection import train_test_split

print("\nSPLITTING DATA INTO TRAINING AND TESTING SETS")

# Separate input features and target variable
X = df.drop("Class", axis=1)
y = df["Class"]

# Split dataset into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Display dataset sizes
print("\nTRAINING DATA SHAPE:")
print(X_train.shape)

print("\nTESTING DATA SHAPE:")
print(X_test.shape)

print("\nTRAINING TARGET DISTRIBUTION:")
print(y_train.value_counts())

print("\nTESTING TARGET DISTRIBUTION:")
print(y_test.value_counts())

print("\nTRAIN-TEST SPLIT COMPLETED SUCCESSFULLY!")


# STEP 19: RANDOM FOREST MODEL TRAINING

from sklearn.ensemble import RandomForestClassifier

print("\nTRAINING RANDOM FOREST MODEL...")

# Create Random Forest model
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

# Train the model
rf_model.fit(X_train, y_train)

print("\nRANDOM FOREST MODEL TRAINED SUCCESSFULLY!")

# Display model information
print("\nMODEL DETAILS:")
print(rf_model)


# STEP 20: FRAUD PREDICTION

print("\nGENERATING FRAUD PREDICTIONS...")

# Predict using testing data
y_pred = rf_model.predict(X_test)

print("\nPREDICTIONS GENERATED SUCCESSFULLY!")

# Display first 20 actual and predicted values
prediction_results = pd.DataFrame({
    "Actual": y_test.values[:20],
    "Predicted": y_pred[:20]
})

print("\nACTUAL VS PREDICTED RESULTS:")
print(prediction_results)

# Count predicted transactions
predicted_counts = pd.Series(y_pred).value_counts()

print("\nPREDICTED LEGITIMATE TRANSACTIONS:")
print(predicted_counts.get(0, 0))

print("\nPREDICTED FRAUDULENT TRANSACTIONS:")
print(predicted_counts.get(1, 0))

print("\nFRAUD PREDICTION COMPLETED!")


# STEP 21: MODEL PERFORMANCE EVALUATION

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

print("\nMODEL PERFORMANCE EVALUATION")

# Calculate performance metrics
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(y_test, y_pred, zero_division=0)

recall = recall_score(y_test, y_pred, zero_division=0)

f1 = f1_score(y_test, y_pred, zero_division=0)

# Display results
print("\nACCURACY:", accuracy)
print("PRECISION:", precision)
print("RECALL:", recall)
print("F1-SCORE:", f1)

# Detailed classification report
print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nMODEL EVALUATION COMPLETED!")


# STEP 22: CONFUSION MATRIX

from sklearn.metrics import confusion_matrix

print("\nCONFUSION MATRIX ANALYSIS")

# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\nCONFUSION MATRIX VALUES:")
print(cm)

# Visualize confusion matrix
plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Legitimate", "Fraudulent"],
    yticklabels=["Legitimate", "Fraudulent"]
)

plt.title("Confusion Matrix - Credit Card Fraud Detection")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.tight_layout()

plt.savefig("outputs/confusion_matrix.png")

plt.show()

print("\nCONFUSION MATRIX SAVED SUCCESSFULLY!")


# STEP 23: ROC CURVE AND AUC SCORE

from sklearn.metrics import roc_curve, roc_auc_score

print("\nROC CURVE ANALYSIS")

# Get fraud probabilities
y_prob = rf_model.predict_proba(X_test)[:, 1]

# Calculate ROC values
fpr, tpr, thresholds = roc_curve(y_test, y_prob)

# Calculate AUC
auc_score = roc_auc_score(y_test, y_prob)

print("\nAUC SCORE:")
print(auc_score)

# Plot ROC curve
plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"Random Forest (AUC = {auc_score:.4f})"
)

# Random classifier reference line
plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.title("ROC Curve - Credit Card Fraud Detection")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig("outputs/roc_curve.png")

plt.show()

print("\nROC CURVE SAVED SUCCESSFULLY!")


# STEP 24: SAVE TRAINED MODEL

import joblib

print("\nSAVING TRAINED RANDOM FOREST MODEL...")

# Save the trained model
joblib.dump(
    rf_model,
    "outputs/fraud_detection_model.pkl"
)

print("\nMODEL SAVED SUCCESSFULLY!")

print("\nMODEL LOCATION:")
print("outputs/fraud_detection_model.pkl")


# STEP 25: LOAD AND TEST SAVED MODEL

import joblib

print("\nLOADING SAVED MODEL...")

# Load saved model
loaded_model = joblib.load(
    "outputs/fraud_detection_model.pkl"
)

print("\nSAVED MODEL LOADED SUCCESSFULLY!")

# Generate predictions using loaded model
loaded_predictions = loaded_model.predict(X_test)

# Compare predictions
print("\nORIGINAL MODEL PREDICTIONS:")
print(y_pred[:10])

print("\nLOADED MODEL PREDICTIONS:")
print(loaded_predictions[:10])

# Verify both predictions
if np.array_equal(y_pred, loaded_predictions):
    print("\nVERIFICATION SUCCESSFUL!")
    print("Both models generated identical predictions.")
else:
    print("\nVERIFICATION FAILED!")

print("\nSAVED MODEL TEST COMPLETED!")


# STEP 26: GENERATE FINAL ANALYSIS REPORT

print("\nGENERATING FINAL ANALYSIS REPORT...")

# Calculate transaction counts
legitimate_count = (df["Class"] == 0).sum()
fraud_count = (df["Class"] == 1).sum()

# Generate report
report = f"""
=========================================
CREDIT CARD FRAUD DETECTION
FINAL DATA ANALYSIS REPORT
=========================================

1. DATASET INFORMATION

Total Transactions: {len(df)}
Total Features: {df.shape[1]}

2. TRANSACTION ANALYSIS

Legitimate Transactions: {legitimate_count}
Fraudulent Transactions: {fraud_count}

Fraud Percentage:
{(fraud_count / len(df)) * 100:.4f}%

3. TRANSACTION AMOUNT ANALYSIS

Average Transaction Amount:
{df['Amount'].mean():.2f}

Maximum Transaction Amount:
{df['Amount'].max():.2f}

Minimum Transaction Amount:
{df['Amount'].min():.2f}

4. MACHINE LEARNING MODEL

Algorithm: Random Forest Classifier
Number of Trees: 100

5. MODEL PERFORMANCE

Accuracy: {accuracy:.4f}
Precision: {precision:.4f}
Recall: {recall:.4f}
F1 Score: {f1:.4f}
AUC Score: {auc_score:.4f}

6. CONCLUSION

The project analyzed real-world credit card
transaction data to identify fraudulent
transactions.

Exploratory Data Analysis helped identify
transaction patterns and class imbalance.

A Random Forest classification model was
trained and evaluated using test data.

The model can help identify suspicious
transactions, but further validation is
required before real-world deployment.

=========================================
END OF REPORT
=========================================
"""

# Save report
with open("outputs/final_analysis_report.txt", "w") as file:
    file.write(report)

print(report)

print("\nFINAL ANALYSIS REPORT SAVED SUCCESSFULLY!")

