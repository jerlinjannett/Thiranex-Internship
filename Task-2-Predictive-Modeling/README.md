# Task 2 – Predictive Modeling Using Machine Learning

## 📌 Project Overview

This project focuses on building a Machine Learning model to predict students' mathematics scores based on their demographic information, reading scores, writing scores, lunch type, parental education, and test preparation course.

The project applies supervised Machine Learning algorithms, trains and tests multiple models, evaluates their performance, and identifies the best-performing model.

## 🎯 Internship Details

- **Internship:** Thiranex – Data Science Internship
- **Task:** Task 2
- **Project Title:** Predictive Modeling Using Machine Learning
- **Domain:** Data Science and Machine Learning

## 🛠️ Technologies and Libraries Used

- Python
- Pandas – Data manipulation and analysis
- NumPy – Numerical operations
- Matplotlib – Data visualization
- Seaborn – Statistical visualization
- Scikit-learn – Machine Learning algorithms and evaluation
- Joblib – Saving and loading trained models

## 📂 Dataset Description

**Dataset:** Students Performance Dataset

- Total Records: 1,000
- Total Features: 8
- Target Variable: `math score`

### Dataset Features

| Feature | Description |
|---|---|
| gender | Student gender |
| race/ethnicity | Student group |
| parental level of education | Parent's education level |
| lunch | Lunch type |
| test preparation course | Test preparation status |
| math score | Target variable |
| reading score | Reading examination score |
| writing score | Writing examination score |

## ⚙️ Project Workflow

1. Data Collection and Loading
2. Exploratory Data Analysis (EDA)
3. Data Cleaning and Preprocessing
4. Handling Categorical Variables using One-Hot Encoding
5. Splitting Dataset into Training and Testing Sets
6. Training Machine Learning Models
7. Evaluating Model Performance
8. Visualizing Model Results
9. Saving the Best Trained Model
10. Predicting Mathematics Scores for New Students

## 🤖 Machine Learning Algorithms Implemented

### 1. Linear Regression
Used to predict mathematics scores by learning the relationship between input features and the target variable.

### 2. Decision Tree Regression
Uses decision-based rules to predict students' mathematics scores.

### 3. Random Forest Regression
Uses multiple decision trees to generate predictions and improve model performance.

## 📊 Model Performance Evaluation

The models were evaluated using the following metrics:

- **MAE:** Mean Absolute Error
- **MSE:** Mean Squared Error
- **RMSE:** Root Mean Squared Error
- **R² Score:** Coefficient of Determination

### Performance Comparison

| Model | MAE | MSE | RMSE | R² Score |
|---|---:|---:|---:|---:|
| Linear Regression | 4.2148 | 29.0952 | 5.3940 | 0.8804 |
| Decision Tree | 4.9315 | 42.7716 | 6.5400 | 0.8242 |
| Random Forest | 4.5674 | 34.6584 | 5.8871 | 0.8576 |

### 🏆 Best Performing Model

**Linear Regression**

- R² Score: 0.8804 (88.04%)
- MAE: 4.2148
- RMSE: 5.3940

Linear Regression achieved the best performance among the three tested models on the held-out test dataset.

## 📈 Data Visualizations

The project includes the following visualizations:

1. Mathematics Score Distribution
2. Comparison of Student Scores
3. Gender-wise Mathematics Performance
4. Test Preparation vs Mathematics Performance
5. Correlation Heatmap
6. Actual vs Predicted Scores
7. MAE and RMSE Comparison
8. R² Score Comparison

All visualization images are available in the `visualizations/` folder.

## 🔮 Prediction System

A separate Python program, `predict.py`, uses the saved Linear Regression model to predict a new student's mathematics score.

The user provides:
- Gender
- Race/Ethnicity
- Parental Education
- Lunch Type
- Test Preparation Status
- Reading Score
- Writing Score

The trained model generates an estimated mathematics score.

## 📁 Project Structure

```text
Task-2-Predictive-Modeling/
│
├── visualizations/
│   ├── actual_vs_predicted.png
│   ├── correlation_heatmap.png
│   ├── error_comparison.png
│   ├── gender_math_performance.png
│   ├── math_score_distribution.png
│   ├── r2_score_comparison.png
│   ├── score_comparison.png
│   └── test_preparation_performance.png
│
├── StudentsPerformance.csv
├── main.py
├── predict.py
├── best_student_performance_model.pkl
├── model_features.pkl
├── .gitignore
└── README.md
```

## 🚀 How to Run the Project

### Step 1: Clone the Repository

```bash
git clone https://github.com/jerlinjannett/Thiranex-Internship.git
```

### Step 2: Navigate to the Project Folder

```bash
cd Thiranex-Internship/Task-2-Predictive-Modeling
```

### Step 3: Install Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
```

### Step 4: Run the Main Program

```bash
python main.py
```

### Step 5: Run the Prediction Program

```bash
python predict.py
```

## 🎓 Learning Outcomes

Through this project, I gained practical experience in:

- Understanding supervised Machine Learning.
- Performing Exploratory Data Analysis.
- Cleaning and preprocessing datasets.
- Encoding categorical variables.
- Training and testing regression models.
- Evaluating models using performance metrics.
- Comparing different Machine Learning algorithms.
- Visualizing model performance.
- Saving and reusing trained Machine Learning models.
- Building a simple prediction system.

