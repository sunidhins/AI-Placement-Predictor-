
# placement_predictor.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

# -----------------------------
# Sample dataset
# -----------------------------
data = {
    'CGPA': [6.5, 7.2, 8.1, 5.9, 7.8, 8.5, 6.8, 7.0, 8.9, 5.5],
    'Aptitude': [55, 60, 78, 40, 72, 85, 58, 65, 92, 35],
    'Projects': [1, 2, 3, 0, 2, 4, 1, 2, 5, 0],
    'Internship': [0, 1, 1, 0, 1, 1, 0, 0, 1, 0],
    'Placed': [0, 1, 1, 0, 1, 1, 0, 1, 1, 0]
}

df = pd.DataFrame(data)

# Features and target
X = df[['CGPA', 'Aptitude', 'Projects', 'Internship']]
y = df['Placed']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Accuracy
pred = model.predict(X_test)
accuracy = accuracy_score(y_test, pred)

print('=' * 45)
print(' AI PLACEMENT PREDICTOR ')
print('=' * 45)
print(f'Model Accuracy: {accuracy * 100:.2f}%')
print()

# User input
cgpa = float(input('Enter CGPA: '))
aptitude = int(input('Enter Aptitude Score (0-100): '))
projects = int(input('Enter Number of Projects: '))
internship = int(input('Internship Experience? (1=Yes, 0=No): '))

student = [[cgpa, aptitude, projects, internship]]

# Prediction
result = model.predict(student)[0]
prob = model.predict_proba(student)[0][1] * 100

print('\\n----- Prediction Result -----')

if result == 1:
    print('Prediction: LIKELY TO BE PLACED')
else:
    print('Prediction: LESS CHANCE OF PLACEMENT')

print(f'Placement Probability: {prob:.2f}%')

# Save model
joblib.dump(model, 'placement_model.pkl')

print('\\nModel saved as placement_model.pkl')
print('Project completed successfully!')