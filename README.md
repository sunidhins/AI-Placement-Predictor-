# AI Placement Predictor

A simple **Machine Learning project in Python** that predicts whether a student is likely to get placed based on academic and skill-related inputs.

## Features

- Predicts placement status
- Shows placement probability
- Uses Logistic Regression
- Saves trained model using Joblib
- Easy to run in VS Code

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Joblib

## Project Structure

```text
AI-Placement-Predictor/
│
├── placement_predictor.py
├── placement_model.pkl
└── README.md
```

## Installation

Open terminal in VS Code and run:

```bash
pip install pandas scikit-learn joblib
```

## Run the Project

```bash
python placement_predictor.py
```

## Sample Input

```text
Enter CGPA: 7.8
Enter Aptitude Score (0-100): 75
Enter Number of Projects: 3
Internship Experience? (1=Yes, 0=No): 1
```

## Sample Output

```text
AI PLACEMENT PREDICTOR
Model Accuracy: 100.00%

Prediction: LIKELY TO BE PLACED
Placement Probability: 96.35%
```

## How It Works

1. Creates a small student placement dataset
2. Splits data into training and testing sets
3. Trains a Logistic Regression model
4. Accepts user input
5. Predicts placement result and probability
6. Saves the trained model as `placement_model.pkl`

## Future Improvements

- Use a larger real-world dataset
- Add a graphical user interface
- Store student records in a database
- Build a web app using Flask or Streamlit

## Author

**Sunidhi N S**  
Electronics and Communication Engineering (ECE) Student

## GitHub

Upload this project to GitHub using:

```bash
git init
git add .
git commit -m "Add AI Placement Predictor project"
git branch -M main
git remote add origin YOUR_GITHUB_REPO_LINK
git push -u origin main
```
