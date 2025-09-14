import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import RocCurveDisplay

df1 = pd.read_csv('heart.csv')
df2 = pd.read_csv('breast-cancer.csv')
df3 = pd.read_csv('diabetes.csv')

df3['age'] = df3['age'].replace([0,1], np.nan)
df3['BMI'] = df3['BMI'].replace([0,1], np.nan)
df3['insulin'] = df3['insulin'].replace([0,1], np.nan)
df3['bp'] = df3['bp'].replace([0,1], np.nan)
df3['Glucose'] = df3['Glucose'].replace([0,1], np.nan)
df3['skin'] = df3['skin'].replace([0,1], np.nan)

df3['age'] = df3['age'].fillna(df3['age'].median())
df3['insulin'] = df3['insulin'].fillna(df3['insulin'].median())
df3['bp'] = df3['bp'].fillna(df3['bp'].median())
df3['BMI'] = df3['BMI'].fillna(df3['BMI'].median())
df3['skin'] = df3['skin'].fillna(df3['skin'].median())
df3['Glucose'] = df3['Glucose'].fillna(df3['Glucose'].median())

X_dia = df3.drop('Outcome', axis=1)
y_dia = df3['Outcome']
X_train_dia, X_test_dia, y_train_dia, y_test_dia = train_test_split(X_dia, y_dia, test_size=0.2, random_state=42, stratify=y_dia)
scaler = StandardScaler()
X_train_dia = scaler.fit_transform(X_train_dia)
X_test_dia = scaler.transform(X_test_dia)
log_dia = LogisticRegression(max_iter=1000)
log_dia.fit(X_train_dia, y_train_dia)
y_pred_dia = log_dia.predict(X_test_dia)
rf_dia = RandomForestClassifier(random_state=42)
rf_dia.fit(X_train_dia, y_train_dia)
acc_log_dia = accuracy_score(y_test_dia, y_pred_dia)
acc_rf_dia = rf_dia.score(X_test_dia, y_test_dia)

X_heart = df1.drop('target', axis=1)
y_heart = df1['target']
X_train_heart, X_test_heart, y_train_heart, y_test_heart = train_test_split(X_heart, y_heart, test_size=0.2, random_state=42, stratify=y_heart)
scaler = StandardScaler()
X_train_heart = scaler.fit_transform(X_train_heart)
X_test_heart = scaler.transform(X_test_heart)
log_heart = LogisticRegression(max_iter=1000)
log_heart.fit(X_train_heart, y_train_heart)
y_pred_heart = log_heart.predict(X_test_heart)
rf_heart = RandomForestClassifier(random_state=42)
rf_heart.fit(X_train_heart, y_train_heart)
acc_log_heart = accuracy_score(y_test_heart, y_pred_heart)
acc_rf_heart = rf_heart.score(X_test_heart, y_test_heart)

if 'id' in df2.columns:
    df2 = df2.drop('id', axis=1)
df2['diagnosis'] = df2['diagnosis'].map({'B': 0, 'M': 1})
X_bc = df2.drop('diagnosis', axis=1)
y_bc = df2['diagnosis']
X_train_bc, X_test_bc, y_train_bc, y_test_bc = train_test_split(X_bc, y_bc, test_size=0.2, random_state=42, stratify=y_bc)
scaler = StandardScaler()
X_train_bc = scaler.fit_transform(X_train_bc)
X_test_bc = scaler.transform(X_test_bc)
log_bc = LogisticRegression(max_iter=1000)
log_bc.fit(X_train_bc, y_train_bc)
y_pred_bc = log_bc.predict(X_test_bc)
rf_bc = RandomForestClassifier(random_state=42)
rf_bc.fit(X_train_bc, y_train_bc)
acc_log_bc = accuracy_score(y_test_bc, y_pred_bc)
acc_rf_bc = rf_bc.score(X_test_bc, y_test_bc)

results_df = pd.DataFrame([
    ["Diabetes", acc_log_dia, acc_rf_dia],
    ["Heart", acc_log_heart, acc_rf_heart],
    ["Breast Cancer", acc_log_bc, acc_rf_bc],
], columns=["Dataset", "Logistic Regression", "Random Forest"])

print(results_df)
