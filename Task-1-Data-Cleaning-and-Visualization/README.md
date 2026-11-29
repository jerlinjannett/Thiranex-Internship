# Task 1 – Data Cleaning and Visualization

Student Performance Analysis using Python, Pandas,
Matplotlib and Seaborn.

# 📊 Student Performance Analysis – Data Cleaning & Visualization

## 📌 Project Overview

This project focuses on cleaning, processing, analyzing, and visualizing student performance data using Python.

The objective is to identify patterns in students' academic performance, compare subject-wise scores, analyze gender distribution, and discover relationships between different subjects.

This project was completed as part of my **Data Science Internship at Thiranex**.

## 🎯 Objectives

- Understand and explore raw datasets.
- Identify and handle missing values.
- Detect and remove duplicate records.
- Identify potential outliers using statistical methods.
- Perform data processing and transformation.
- Create meaningful visualizations.
- Generate insights through data analysis.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming |
| Pandas | Data cleaning and manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Jupyter Notebook | Interactive data analysis |

## 📂 Project Structure

```text
Data-Cleaning-Visualization/
│
├── Data_Cleaning_and_Visualization.ipynb
├── StudentsPerformance.csv
├── cleaned_students_performance.csv
├── project_insights.txt
│
├── gender_distribution.png
├── subject_wise_average_scores.png
├── score_distribution.png
├── performance_category.png
├── correlation_heatmap.png
│
├── Professional_Student_Dashboard.png
└── README.md
```

## 🔍 Project Workflow

### 1. Data Loading and Exploration
- Loaded the student performance dataset using Pandas.
- Examined dataset dimensions and column names.
- Checked data types and statistical summaries.

### 2. Data Cleaning
- Checked missing values using `isnull()`.
- Visualized missing values using a heatmap.
- Checked duplicate records.
- Detected potential outliers using the IQR method.

### 3. Data Processing
- Calculated total student scores.
- Calculated average subject scores.
- Categorized student performance into:
  - Excellent
  - Good
  - Needs Improvement

### 4. Data Visualization
Created the following visualizations:

- Gender Distribution
- Subject-wise Average Scores
- Score Distribution Histograms
- Student Performance Category Pie Chart
- Subject Correlation Heatmap

### 5. Dashboard Development

Developed a professional analytics dashboard containing:

- Total Students
- Overall Average Score
- Highest Individual Average
- Excellent Student Count
- Gender Distribution
- Subject-wise Score Comparison
- Performance Category Distribution
- Subject Correlation Analysis

## 📈 Key Findings

| Metric | Result |
|---|---:|
| Total Students | 1,000 |
| Overall Average Score | 67.77 |
| Highest Individual Average | 100.00 |
| Excellent Students | 324 |
| Good Students | 573 |
| Needs Improvement | 103 |

### Subject-wise Average Scores

| Subject | Average Score |
|---|---:|
| Mathematics | 68.1 |
| Reading | 69.2 |
| Writing | 68.1 |

### Important Insights

- Reading has the highest average score among the three subjects.
- Mathematics and Writing have similar average scores.
- 57.3% of students belong to the Good performance category.
- 32.4% of students belong to the Excellent category.
- 10.3% of students fall into the Needs Improvement category.
- Reading and Writing scores show a strong positive correlation of approximately 0.95.

## 📊 Dashboard Preview

The project includes a professional Student Performance Analytics Dashboard with KPI cards, charts, and correlation analysis.

**Dashboard file:** `Professional_Student_Dashboard.png`

## 💡 Skills Gained

- Data Cleaning
- Data Preprocessing
- Exploratory Data Analysis (EDA)
- Statistical Analysis
- Data Visualization
- Data Storytelling
- Python Programming
- Jupyter Notebook

## 🚀 How to Run the Project

1. Clone or download this repository.
2. Install the required Python libraries.

```bash
pip install pandas numpy matplotlib seaborn jupyter
```

3. Open Jupyter Notebook.

```bash
jupyter notebook
```

4. Open `Data_Cleaning_and_Visualization.ipynb`.
5. Run the notebook cells sequentially.

