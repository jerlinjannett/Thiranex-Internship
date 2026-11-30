# Exploratory Data Analysis (EDA) – Student Performance Analysis

## Project Overview

This project performs Exploratory Data Analysis (EDA) on a Student Performance Dataset containing 1,000 student records.

The main objective is to identify patterns, trends, relationships, and factors associated with students' academic performance using Python and data visualization techniques.

## Objectives

- Understand the structure of the dataset.
- Perform statistical analysis.
- Identify missing values and data distributions.
- Analyze relationships between student scores.
- Identify factors associated with academic performance.
- Generate meaningful insights using visualizations.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- VS Code

## Dataset Description

The dataset contains 1,000 records and 8 original columns.

| Column | Description |
|---|---|
| Gender | Student gender |
| Race/Ethnicity | Student group |
| Parental Level of Education | Parents' education |
| Lunch | Lunch category |
| Test Preparation Course | Preparation status |
| Math Score | Mathematics marks |
| Reading Score | Reading marks |
| Writing Score | Writing marks |

## Project Methodology

1. Data Loading
2. Dataset Understanding
3. Missing Value Analysis
4. Statistical Analysis
5. Univariate Analysis
6. Bivariate Analysis
7. Correlation Analysis
8. Key Factor Analysis
9. Overall Performance Analysis
10. Insights and Findings Report

## Visualizations

The project generates the following visualizations:

- Math Score Distribution
- Reading Score Distribution
- Writing Score Distribution
- Gender Distribution
- Math vs Reading
- Math vs Writing
- Reading vs Writing
- Average Scores by Gender
- Correlation Heatmap
- Test Preparation Analysis
- Parental Education Analysis
- Lunch Type Analysis
- Overall Average Score Distribution

All generated charts are stored in the `visualizations` folder.

## Key Findings

1. Reading has the highest average score of 69.17.
2. Mathematics has the lowest average score of 66.09.
3. Female students have higher average reading and writing scores.
4. Male students have a higher average mathematics score.
5. Students who completed test preparation have higher average scores in all three subjects.
6. Students whose parents have a master's degree have the highest average reading and writing scores.
7. The overall average student performance is 67.77.

## Project Structure

```text
Task-3-Exploratory-Data-Analysis/
│
├── dataset/
│   └── StudentsPerformance.csv
│
├── visualizations/
│   ├── math_score_distribution.png
│   ├── reading_score_distribution.png
│   ├── writing_score_distribution.png
│   ├── gender_distribution.png
│   ├── math_vs_reading.png
│   ├── math_vs_writing.png
│   ├── reading_vs_writing.png
│   ├── average_scores_by_gender.png
│   ├── correlation_heatmap.png
│   ├── test_preparation_analysis.png
│   ├── parental_education_analysis.png
│   ├── lunch_type_analysis.png
│   └── overall_average_score.png
│
├── main.py
├── EDA_Insights_Report.txt
└── README.md
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd Task-3-Exploratory-Data-Analysis
```

### 3. Install required libraries

```bash
pip install pandas numpy matplotlib seaborn
```

### 4. Run the Python program

```bash
python main.py
```

## Expected Outcome

This project demonstrates practical skills in data analysis, statistical interpretation, data visualization, and insight generation using Python.

## Conclusion

The project successfully explores student performance data and identifies meaningful relationships between academic scores and different student-related factors. It develops practical experience in Exploratory Data Analysis and data-driven decision-making.

