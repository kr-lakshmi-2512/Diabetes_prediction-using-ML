import warnings
warnings.filterwarnings('ignore')
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

# load and clean
text = pd.read_csv('diabetes.csv')
cols=['Glucose','BloodPressure','SkinThickness','Insulin','BMI']
text[cols] = text[cols].replace(0, text[cols].median())
X=text.drop('Outcome',axis=1); y=text['Outcome']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

print('split',X_train.shape,X_test.shape)

models=[
 ('hgb',HistGradientBoostingClassifier(random_state=42)),
 ('rf',RandomForestClassifier(random_state=42,n_estimators=200,max_depth=6)),
 ('xgb',XGBClassifier(random_state=42,eval_metric='logloss',use_label_encoder=False,n_estimators=200,max_depth=4,learning_rate=0.05,subsample=0.8))
]
for name,m in models:
    m.fit(X_train,y_train)
    print(name, accuracy_score(y_test,m.predict(X_test)))

stack = StackingClassifier(estimators=[('rf',models[1][1]),('xgb',models[2][1])], final_estimator=LogisticRegression(max_iter=1000), n_jobs=-1)
stack.fit(X_train,y_train)
print('stack', accuracy_score(y_test, stack.predict(X_test)))

param={'max_iter':[100,200,300],'max_depth':[3,4,5],'learning_rate':[0.01,0.05,0.1],'l2_regularization':[0,0.1,1.0]}
g=GridSearchCV(HistGradientBoostingClassifier(random_state=42), param, cv=5, scoring='accuracy', n_jobs=-1)
g.fit(X_train,y_train)
print('hgb best', g.best_params_, accuracy_score(y_test, g.predict(X_test)))
