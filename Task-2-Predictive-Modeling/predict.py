
import pandas as pd
import joblib

print("STUDENT MATHEMATICS SCORE PREDICTION")
print("-----------------------------------")

# Load the saved model
model = joblib.load("best_student_performance_model.pkl")

# Load the training feature names
features = joblib.load("model_features.pkl")

# Get student details
gender = input("Enter gender (male/female): ").lower()
race = input("Enter race/ethnicity (group A/B/C/D/E): ").upper()
parent_education = input(
    "Enter parental education: "
).lower()

lunch = input("Enter lunch type (standard/free or reduced): ").lower()
preparation = input(
    "Enter test preparation (completed/none): "
).lower()

reading_score = float(input("Enter reading score (0-100): "))
writing_score = float(input("Enter writing score (0-100): "))

# Create a student record
student = pd.DataFrame([{
    "gender": gender,
    "race/ethnicity": "group " + race.replace("group ", ""),
    "parental level of education": parent_education,
    "lunch": lunch,
    "test preparation course": preparation,
    "reading score": reading_score,
    "writing score": writing_score
}])

# Convert text categories into numerical columns
student_encoded = pd.get_dummies(
    student,
    drop_first=True,
    dtype=int
)

# Match the training columns
student_encoded = student_encoded.reindex(
    columns=features,
    fill_value=0
)

# Predict mathematics score
prediction = model.predict(student_encoded)

print("\n========== PREDICTION RESULT ==========")
print("Predicted Mathematics Score:", round(prediction[0], 2))
print("======================================")
