import warnings
warnings.filterwarnings('ignore')
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier

df = pd.read_csv('diabetes.csv')
cols = ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']
df[cols] = df[cols].replace(0, df[cols].median())
X = df.drop('Outcome', axis=1)
y = df['Outcome']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = XGBClassifier(eval_metric='logloss', random_state=42, use_label_encoder=False)
model.fit(X_train, y_train)
print('xgb default', accuracy_score(y_test, model.predict(X_test)))

params = {
    'n_estimators': [100, 200, 300],
    'max_depth': [3, 4, 5, 6],
    'learning_rate': [0.01, 0.05, 0.1],
    'subsample': [0.7, 0.8, 1.0]
}
grid = GridSearchCV(XGBClassifier(eval_metric='logloss', random_state=42, use_label_encoder=False), params, cv=5, scoring='accuracy', n_jobs=-1)
grid.fit(X_train, y_train)
print('xgb best', grid.best_params_, accuracy_score(y_test, grid.predict(X_test)))
with open('xgb_result.txt', 'w') as f:
    f.write('xgb default ' + str(accuracy_score(y_test, model.predict(X_test))) + '\n')
    f.write('xgb best ' + str(grid.best_params_) + ' ' + str(accuracy_score(y_test, grid.predict(X_test))) + '\n')
