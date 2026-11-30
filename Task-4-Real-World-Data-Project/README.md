# 💳 Real-World Financial Data Analysis
## Credit Card Fraud Detection Using Machine Learning

---

## 📌 Project Overview

This project focuses on analyzing real-world credit card transaction data to identify fraudulent transactions using Python and Machine Learning.

The project performs data cleaning, exploratory data analysis (EDA), statistical analysis, data visualization, and predictive modeling using a **Random Forest Classifier**.

It aims to identify patterns in financial transactions and distinguish legitimate transactions from fraudulent ones.

## 🏢 Domain

**Finance – Financial Fraud Detection**

## 🎯 Objectives

- Analyze real-world financial transaction data.
- Identify legitimate and fraudulent transactions.
- Discover transaction patterns and correlations.
- Visualize important financial insights.
- Build a Machine Learning model for fraud detection.
- Evaluate model performance using classification metrics.

## 📊 Dataset

**Credit Card Fraud Detection Dataset – Kaggle**

Dataset link: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

### Original Dataset Details

| Description | Value |
|---|---:|
| Total transactions | 284,807 |
| Fraudulent transactions | 492 |
| Legitimate transactions | 284,315 |
| Input features | 30 |
| Target column | 1 (`Class`) |

**Target Variable:**
- `Class = 0` – Legitimate Transaction
- `Class = 1` – Fraudulent Transaction

**Note:** The dataset is highly imbalanced because fraudulent transactions represent only a small percentage of all transactions.

The dataset must be downloaded separately from Kaggle and placed inside the `dataset` folder before running the project.

## 🛠️ Technologies Used

- **Python** – Programming language
- **Pandas** – Data manipulation and analysis
- **NumPy** – Numerical computations
- **Matplotlib** – Data visualization
- **Seaborn** – Statistical visualization
- **Scikit-learn** – Machine Learning and model evaluation
- **Joblib** – Model saving and loading
- **VS Code** – Development environment

## 🔄 Project Workflow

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
17. Confusion Matrix Analysis
18. ROC Curve and AUC Analysis
19. Model Saving and Loading
20. Final Report Generation

## 📈 Data Visualizations

The project generates the following visualizations:

| Visualization | Purpose |
|---|---|
| Transaction Distribution | Compares legitimate and fraudulent transactions |
| Transaction Amount Boxplot | Analyzes transaction amount distribution |
| Hourly Transaction Analysis | Examines transaction patterns over time |
| Correlation Heatmap | Displays relationships between dataset features |
| Top Fraud-Related Features | Shows features with the strongest correlations with fraud |
| Confusion Matrix | Evaluates classification predictions |
| ROC Curve | Evaluates model performance across classification thresholds |

## 🤖 Machine Learning Algorithm

**Random Forest Classifier**

A Random Forest Classifier is used to identify fraudulent credit card transactions.

### Model Configuration

| Parameter | Value |
|---|---|
| Algorithm | Random Forest Classifier |
| Number of estimators | 100 |
| Random state | 42 |
| Class weighting | Balanced |
| Training data | 80% |
| Testing data | 20% |

The dataset is split using stratified sampling to preserve the original class distribution in both training and testing datasets.

## 📋 Model Evaluation Metrics

The trained model is evaluated using the following metrics:

- **Accuracy** – Measures overall prediction correctness.
- **Precision** – Measures how many transactions predicted as fraud are actually fraudulent.
- **Recall** – Measures how many actual fraudulent transactions are correctly identified.
- **F1-score** – Represents the balance between precision and recall.
- **ROC-AUC Score** – Measures the model's ability to distinguish between legitimate and fraudulent transactions.

The actual model evaluation results are available in:

`outputs/final_analysis_report.txt`

## 📁 Project Structure

```text
Task-4-Real-World-Data-Project/
│
├── dataset/
│   └── creditcard.csv
│       (Downloaded separately from Kaggle)
│
├── outputs/
│   ├── transaction_distribution.png
│   ├── transaction_amount_boxplot.png
│   ├── hourly_transaction_analysis.png
│   ├── correlation_heatmap.png
│   ├── top_fraud_features.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── final_analysis_report.txt
│
├── real_world_analysis.py
├── requirements.txt
├── README.md
└── .gitignore
```

**Note:**
- The original dataset is not uploaded to GitHub.
- The cleaned dataset (`cleaned_creditcard.csv`) is generated locally and excluded from GitHub.
- The trained model (`fraud_detection_model.pkl`) is generated locally and excluded from GitHub.
- Visualization images and the final analysis report are included in the repository.

## ⚙️ How to Run the Project

### Step 1: Clone the Repository

```bash
git clone https://github.com/jerlinjannett/Thiranex-Internship.git
```

### Step 2: Navigate to the Project Folder

```bash
cd Thiranex-Internship/Task-4-Real-World-Data-Project
```

### Step 3: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 4: Download the Dataset

Download the Credit Card Fraud Detection Dataset from Kaggle.

Place the downloaded `creditcard.csv` file inside:

```text
dataset/creditcard.csv
```

### Step 5: Run the Python Program

```bash
python real_world_analysis.py
```

### Step 6: View the Results

After execution, the generated visualizations, cleaned dataset, trained model, and final analysis report will be available inside the `outputs` folder.

## 🎓 Key Learnings

Through this project, I gained practical experience in:

- Real-world financial data analysis.
- Data cleaning and preprocessing.
- Exploratory Data Analysis (EDA).
- Statistical analysis.
- Data visualization.
- Machine Learning classification.
- Training and testing datasets.
- Model performance evaluation.
- Fraud pattern identification.
- Saving and loading Machine Learning models.

## 🏁 Conclusion

This project demonstrates the application of Data Science and Machine Learning techniques to solve a real-world financial problem.

The Random Forest Classifier helps classify credit card transactions into legitimate and fraudulent categories.

By combining data preprocessing, exploratory analysis, visualization, and predictive modeling, this project provides practical experience in the complete Data Science workflow.
