
# ==========================================
# TASK 3: EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================

# Step 1: Import required libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("LIBRARIES IMPORTED SUCCESSFULLY!")


# Step 2: Load the dataset

df = pd.read_csv("dataset/StudentsPerformance.csv")

print("\nDATASET LOADED SUCCESSFULLY!")

print("\nFIRST 5 ROWS OF DATASET")
print(df.head())

print("\nDATASET SHAPE")
print(df.shape)


# Step 3: Understand the dataset

print("\nDATASET INFORMATION")
print(df.info())

print("\nCOLUMN NAMES")
print(df.columns)

print("\nDATA TYPES")
print(df.dtypes)

print("\nNUMBER OF ROWS AND COLUMNS")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])


# Step 4: Check missing values

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nTOTAL MISSING VALUES")
print(df.isnull().sum().sum())


# Step 5: Statistical Analysis

print("\nSTATISTICAL SUMMARY")
print(df.describe())

# Calculate mean
print("\nMEAN SCORES")
print("Math Mean:", df["math score"].mean())
print("Reading Mean:", df["reading score"].mean())
print("Writing Mean:", df["writing score"].mean())

# Calculate median
print("\nMEDIAN SCORES")
print("Math Median:", df["math score"].median())
print("Reading Median:", df["reading score"].median())
print("Writing Median:", df["writing score"].median())

# Calculate mode
print("\nMODE SCORES")
print("Math Mode:", df["math score"].mode()[0])
print("Reading Mode:", df["reading score"].mode()[0])
print("Writing Mode:", df["writing score"].mode()[0])

# Calculate standard deviation
print("\nSTANDARD DEVIATION")
print("Math:", df["math score"].std())
print("Reading:", df["reading score"].std())
print("Writing:", df["writing score"].std())


# Step 6: Univariate Analysis

# Math Score Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["math score"], bins=15, kde=True)
plt.title("Distribution of Math Scores")
plt.xlabel("Math Score")
plt.ylabel("Number of Students")
plt.savefig("visualizations/math_score_distribution.png")
plt.show(block=False)
plt.pause(2)
plt.close()

# Reading Score Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["reading score"], bins=15, kde=True)
plt.title("Distribution of Reading Scores")
plt.xlabel("Reading Score")
plt.ylabel("Number of Students")
plt.savefig("visualizations/reading_score_distribution.png")
plt.show(block=False)
plt.pause(2)
plt.close()

# Writing Score Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["writing score"], bins=15, kde=True)
plt.title("Distribution of Writing Scores")
plt.xlabel("Writing Score")
plt.ylabel("Number of Students")
plt.savefig("visualizations/writing_score_distribution.png")
plt.show(block=False)
plt.pause(2)
plt.close()

print("\nUNIVARIATE ANALYSIS COMPLETED!")


# Gender Distribution

plt.figure(figsize=(6, 5))
sns.countplot(data=df, x="gender")
plt.title("Gender Distribution of Students")
plt.xlabel("Gender")
plt.ylabel("Number of Students")
plt.savefig("visualizations/gender_distribution.png")
plt.show(block=False)
plt.pause(2)
plt.close()

print("\nGENDER DISTRIBUTION ANALYSIS COMPLETED!")


# Step 7: Bivariate Analysis

# Math Score vs Reading Score

plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="math score",
    y="reading score",
    hue="gender"
)

plt.title("Math Score vs Reading Score")
plt.xlabel("Math Score")
plt.ylabel("Reading Score")
plt.savefig("visualizations/math_vs_reading.png")
plt.show(block=False)
plt.pause(2)
plt.close()


# Math Score vs Writing Score

plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="math score",
    y="writing score",
    hue="gender"
)

plt.title("Math Score vs Writing Score")
plt.xlabel("Math Score")
plt.ylabel("Writing Score")
plt.savefig("visualizations/math_vs_writing.png")
plt.show(block=False)
plt.pause(2)
plt.close()

# Reading Score vs Writing Score

plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="reading score",
    y="writing score",
    hue="gender"
)

plt.title("Reading Score vs Writing Score")
plt.xlabel("Reading Score")
plt.ylabel("Writing Score")
plt.savefig("visualizations/reading_vs_writing.png")
plt.show(block=False)
plt.pause(2)
plt.close()


# Average Scores by Gender

gender_scores = df.groupby("gender")[
    ["math score", "reading score", "writing score"]
].mean()

print("\nAVERAGE SCORES BY GENDER")
print(gender_scores)

gender_scores.plot(kind="bar", figsize=(9, 5))

plt.title("Average Student Scores by Gender")
plt.xlabel("Gender")
plt.ylabel("Average Score")
plt.xticks(rotation=0)
plt.legend(title="Subjects")

plt.savefig("visualizations/average_scores_by_gender.png")
plt.show(block=False)
plt.pause(2)
plt.close()

print("\nBIVARIATE ANALYSIS COMPLETED!")


# Step 8: Correlation Analysis

# Select numerical columns
numeric_df = df.select_dtypes(include=np.number)

# Calculate correlation matrix
correlation_matrix = numeric_df.corr()

print("\nCORRELATION MATRIX")
print(correlation_matrix)

# Create correlation heatmap
plt.figure(figsize=(8, 6))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Heatmap of Student Performance")

plt.savefig("visualizations/correlation_heatmap.png")

plt.show(block=False)
plt.pause(2)
plt.close()

print("\nCORRELATION ANALYSIS COMPLETED!")


# Step 9: Analyze Key Factors

# Calculate average scores based on test preparation

preparation_scores = df.groupby("test preparation course")[
    ["math score", "reading score", "writing score"]
].mean()

print("\nAVERAGE SCORES BASED ON TEST PREPARATION")
print(preparation_scores)

preparation_scores.plot(kind="bar", figsize=(9, 5))

plt.title("Test Preparation vs Student Performance")
plt.xlabel("Test Preparation Course")
plt.ylabel("Average Score")
plt.xticks(rotation=0)
plt.legend(title="Subjects")

plt.tight_layout()
plt.savefig("visualizations/test_preparation_analysis.png")

plt.show(block=False)
plt.pause(2)
plt.close()


# Parental Education Analysis

parent_scores = df.groupby("parental level of education")[
    ["math score", "reading score", "writing score"]
].mean()

print("\nPARENTAL EDUCATION VS STUDENT PERFORMANCE")
print(parent_scores)

parent_scores.plot(kind="bar", figsize=(11, 6))

plt.title("Parental Education vs Student Performance")
plt.xlabel("Parental Education")
plt.ylabel("Average Score")
plt.xticks(rotation=30, ha="right")
plt.legend(title="Subjects")

plt.tight_layout()
plt.savefig("visualizations/parental_education_analysis.png")

plt.show(block=False)
plt.pause(2)
plt.close()


# Lunch Type Analysis

lunch_scores = df.groupby("lunch")[
    ["math score", "reading score", "writing score"]
].mean()

print("\nLUNCH TYPE VS STUDENT PERFORMANCE")
print(lunch_scores)

lunch_scores.plot(kind="bar", figsize=(8, 5))

plt.title("Lunch Type vs Student Performance")
plt.xlabel("Lunch Type")
plt.ylabel("Average Score")
plt.xticks(rotation=0)
plt.legend(title="Subjects")

plt.tight_layout()
plt.savefig("visualizations/lunch_type_analysis.png")

plt.show(block=False)
plt.pause(2)
plt.close()

print("\nKEY FACTOR ANALYSIS COMPLETED!")


# Overall Student Performance

df["average score"] = df[
    ["math score", "reading score", "writing score"]
].mean(axis=1)

print("\nOVERALL AVERAGE SCORE")
print(df["average score"].describe())

plt.figure(figsize=(8, 5))

sns.histplot(
    df["average score"],
    bins=15,
    kde=True
)

plt.title("Distribution of Overall Student Performance")
plt.xlabel("Average Score")
plt.ylabel("Number of Students")

plt.tight_layout()
plt.savefig("visualizations/overall_average_score.png")

plt.show(block=False)
plt.pause(2)
plt.close()


# Step 10: Generate EDA Insights and Findings

print("\n====================================")
print(" EXPLORATORY DATA ANALYSIS REPORT")
print("====================================")

# Average subject scores
math_avg = df["math score"].mean()
reading_avg = df["reading score"].mean()
writing_avg = df["writing score"].mean()

print("\n1. AVERAGE SUBJECT SCORES")
print("Math Score:", round(math_avg, 2))
print("Reading Score:", round(reading_avg, 2))
print("Writing Score:", round(writing_avg, 2))

# Highest and lowest performing subjects
subject_averages = {
    "Math": math_avg,
    "Reading": reading_avg,
    "Writing": writing_avg
}

highest_subject = max(subject_averages, key=subject_averages.get)
lowest_subject = min(subject_averages, key=subject_averages.get)

print("\n2. SUBJECT PERFORMANCE")
print("Highest Average:", highest_subject)
print("Lowest Average:", lowest_subject)

# Gender analysis
gender_analysis = df.groupby("gender")[
    ["math score", "reading score", "writing score"]
].mean()

print("\n3. GENDER PERFORMANCE")
print(gender_analysis)

# Test preparation analysis
preparation_analysis = df.groupby("test preparation course")[
    ["math score", "reading score", "writing score"]
].mean()

print("\n4. TEST PREPARATION ANALYSIS")
print(preparation_analysis)

# Parental education analysis
parent_analysis = df.groupby("parental level of education")[
    ["math score", "reading score", "writing score"]
].mean()

print("\n5. PARENTAL EDUCATION ANALYSIS")
print(parent_analysis)

# Overall performance
print("\n6. OVERALL STUDENT PERFORMANCE")
print("Average Score:", round(df["average score"].mean(), 2))
print("Highest Score:", df["average score"].max())
print("Lowest Score:", df["average score"].min())

print("\n====================================")
print(" EDA REPORT GENERATED SUCCESSFULLY")
print("====================================")


# Step 11: Save EDA Report

with open("EDA_Insights_Report.txt", "w", encoding="utf-8") as file:

    file.write("EXPLORATORY DATA ANALYSIS REPORT\n")
    file.write("================================\n\n")

    file.write("AVERAGE SUBJECT SCORES\n")
    file.write(f"Math: {math_avg:.2f}\n")
    file.write(f"Reading: {reading_avg:.2f}\n")
    file.write(f"Writing: {writing_avg:.2f}\n\n")

    file.write("SUBJECT PERFORMANCE\n")
    file.write(f"Highest Subject: {highest_subject}\n")
    file.write(f"Lowest Subject: {lowest_subject}\n\n")

    file.write("GENDER PERFORMANCE\n")
    file.write(gender_analysis.to_string())
    file.write("\n\n")

    file.write("TEST PREPARATION ANALYSIS\n")
    file.write(preparation_analysis.to_string())
    file.write("\n\n")

    file.write("PARENTAL EDUCATION ANALYSIS\n")
    file.write(parent_analysis.to_string())
    file.write("\n\n")

    file.write("OVERALL PERFORMANCE\n")
    file.write(f"Average: {df['average score'].mean():.2f}\n")
    file.write(f"Highest: {df['average score'].max():.2f}\n")
    file.write(f"Lowest: {df['average score'].min():.2f}\n")

print("\nEDA_Insights_Report.txt SAVED SUCCESSFULLY!")
