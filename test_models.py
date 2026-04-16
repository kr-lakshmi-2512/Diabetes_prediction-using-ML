import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline

df = pd.read_csv('diabetes.csv')
cols = ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']
df[cols] = df[cols].replace(0, df[cols].median())
X = df.drop('Outcome', axis=1)
y = df['Outcome']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print('shape', X_train.shape, X_test.shape)
models = [
    ('rf', Pipeline([('scaler', StandardScaler()), ('clf', RandomForestClassifier(random_state=42))])),
    ('gb', Pipeline([('scaler', StandardScaler()), ('clf', GradientBoostingClassifier(random_state=42))])),
    ('hg', Pipeline([('scaler', StandardScaler()), ('clf', HistGradientBoostingClassifier(random_state=42))])),
    ('lr', Pipeline([('scaler', StandardScaler()), ('clf', LogisticRegression(max_iter=2000, random_state=42))])),
    ('svc', Pipeline([('scaler', StandardScaler()), ('clf', SVC(kernel='rbf', probability=True, random_state=42))]))
]
for name, pipe in models:
    pipe.fit(X_train, y_train)
    print(name, accuracy_score(y_test, pipe.predict(X_test)))

params_rf = {'clf__n_estimators': [100,200,300], 'clf__max_depth': [4,6,8,10,None], 'clf__min_samples_split': [2,5,10]}
rf = GridSearchCV(models[0][1], params_rf, cv=5, scoring='accuracy', n_jobs=-1)
rf.fit(X_train, y_train)
print('rf best', rf.best_params_, accuracy_score(y_test, rf.predict(X_test)))

params_gb = {'clf__learning_rate': [0.01,0.05,0.1], 'clf__max_depth': [3,4,5], 'clf__n_estimators': [100,200,300]}
gb = GridSearchCV(models[1][1], params_gb, cv=5, scoring='accuracy', n_jobs=-1)
gb.fit(X_train, y_train)
print('gb best', gb.best_params_, accuracy_score(y_test, gb.predict(X_test)))

params_svc = {'clf__C': [0.1,1,10], 'clf__gamma': ['scale','auto']}
svc = GridSearchCV(models[4][1], params_svc, cv=5, scoring='accuracy', n_jobs=-1)
svc.fit(X_train, y_train)
print('svc best', svc.best_params_, accuracy_score(y_test, svc.predict(X_test)))
