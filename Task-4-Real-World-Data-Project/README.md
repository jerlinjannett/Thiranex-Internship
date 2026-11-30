
# Real-World Financial Data Analysis
## Credit Card Fraud Detection Using Machine Learning

### Project Overview
This project focuses on analyzing real-world credit card transaction data to identify fraudulent transactions using Python and Machine Learning.

The project performs data cleaning, exploratory data analysis, statistical analysis, data visualization, and predictive modeling using a Random Forest Classifier.

### Domain
Finance

### Objectives
- Analyze real-world financial transaction data.
- Identify legitimate and fraudulent transactions.
- Discover transaction patterns and correlations.
- Visualize important financial insights.
- Build a Machine Learning model for fraud detection.
- Evaluate model performance.

### Dataset
Credit Card Fraud Detection Dataset (Kaggle)

Dataset link:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Original dataset details:
- 284,807 transactions
- 492 fraudulent transactions
- 30 input features
- 1 target column (Class)

Class 0 = Legitimate Transaction
Class 1 = Fraudulent Transaction

### Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- VS Code

### Project Workflow

1. Dataset Collection
2. Data Loading
3. Dataset Understanding
4. Missing Value Analysis
5. Duplicate Detection
6. Data Cleaning
7. Exploratory Data Analysis
8. Transaction Distribution Analysis
9. Transaction Amount Analysis
10. Transaction Time Analysis
11. Correlation Analysis
12. Fraud Pattern Identification
13. Training and Testing Split
14. Random Forest Model Training
15. Fraud Prediction
16. Model Performance Evaluation
17. Confusion Matrix
18. ROC Curve and AUC Analysis
19. Model Saving and Loading
20. Final Report Generation

### Visualizations

The project generates the following visualizations:

- Transaction Distribution
- Transaction Amount Boxplot
- Hourly Transaction Analysis
- Correlation Heatmap
- Top Fraud-Related Features
- Confusion Matrix
- ROC Curve

### Machine Learning Algorithm

Random Forest Classifier

Model configuration:
- Number of estimators: 100
- Random state: 42
- Class weighting: Balanced

### Model Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC Score

Actual evaluation results are available in:
outputs/final_analysis_report.txt

### Project Structure

Task-4-Real-World-Data-Project/
│
├── dataset/
│   └── creditcard.csv
│
├── outputs/
│   ├── cleaned_creditcard.csv
│   ├── transaction_distribution.png
│   ├── transaction_amount_boxplot.png
│   ├── hourly_transaction_analysis.png
│   ├── correlation_heatmap.png
│   ├── top_fraud_features.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── fraud_detection_model.pkl
│   └── final_analysis_report.txt
│
├── real_world_analysis.py
├── requirements.txt
└── README.md

### How to Run the Project

1. Clone the repository.
2. Install the required libraries:

pip install -r requirements.txt

3. Download the Kaggle dataset.
4. Place creditcard.csv inside the dataset folder.
5. Run the Python program:

python real_world_analysis.py

### Key Learnings

- Real-world financial data analysis
- Data cleaning and preprocessing
- Exploratory Data Analysis
- Statistical analysis
- Data visualization
- Machine Learning classification
- Model evaluation
- Fraud pattern identification

### Conclusion

This project demonstrates the application of Data Science and Machine Learning techniques to a real-world financial problem.

The Random Forest model helps classify credit card transactions into legitimate and fraudulent categories.

The project provides practical experience in the complete data analysis and predictive modeling workflow.

