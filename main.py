
# PIMA DIABETES PREDICTION


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

import matplotlib
matplotlib.use('Agg')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import HistGradientBoostingClassifier


# LOAD DATASET

df = pd.read_csv("diabetes.csv")

print("First 5 rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())


# DATA CLEANING

# Replace 0 values with median (invalid in some columns)
cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in cols:
    df[col] = df[col].replace(0, df[col].median())


# DATA VISUALIZATION

plt.figure(figsize=(8,6))
sns.countplot(x='Outcome', data=df)
plt.title("Diabetes Count")
plt.xlabel("Outcome")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig('outcome_bar_graph.png')
plt.close()

plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Feature Correlation")
plt.tight_layout()
plt.savefig('feature_correlation_heatmap.png')
plt.close()


# SPLIT DATA

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)


# MODEL TRAINING

model = HistGradientBoostingClassifier(random_state=42)
model.fit(X_train, y_train)


# PREDICTION

y_pred = model.predict(X_test)
y_pred_train = model.predict(X_train)

accuracy = accuracy_score(y_test, y_pred)
accuracy_train = accuracy_score(y_train, y_pred_train)

print("\n=== MODEL ACCURACY ===")
print(f"Training Accuracy (existing data): {accuracy_train:.4f} ({accuracy_train*100:.2f}%)")
print(f"Test Accuracy (new data): {accuracy:.4f} ({accuracy*100:.2f}%)")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['No Diabetes', 'Diabetes'],
            yticklabels=['No Diabetes', 'Diabetes'])
plt.title('Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
plt.close()


# OLD TUNING SECTION REMOVED

# Save model and scaler for deployment
joblib.dump(model, 'diabetes_model.pkl')
joblib.dump(scaler, 'scaler.pkl')


# TEST WITH NEW SAMPLE

new_sample = pd.DataFrame([[6,148,72,35,0,33.6,0.627,50]], columns=X.columns)  # Example input

new_sample_scaled = scaler.transform(new_sample)
prediction = model.predict(new_sample_scaled)

print("\nNew Sample Prediction (0 = No Diabetes, 1 = Diabetes):", prediction[0])