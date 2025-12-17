import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Load dataset
df = pd.read_csv("kaggle_diabetes.csv")

# rename to match previous naming style (if needed)
if 'DiabetesPedigreeFunction' in df.columns:
    df = df.rename(columns={'DiabetesPedigreeFunction': 'DPF'})

# Features and target
X = df.drop(columns=['Outcome'])
y = df['Outcome']

# Replace zeros where appropriate with NaN (same strategy)
cols_with_zero = ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']
for col in cols_with_zero:
    if col in X.columns:
        X[col] = X[col].replace(0, np.nan)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Build pipeline: impute -> scale -> classifier
pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),   # median handles skewness better
    ('scaler', StandardScaler()),
    ('clf', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
])

pipeline.fit(X_train, y_train)

# Evaluate
y_pred = pipeline.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Save model
joblib.dump(pipeline, "model.joblib")
print("Saved model to model.joblib")
