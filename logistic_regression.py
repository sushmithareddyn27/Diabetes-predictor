#importing libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns 
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,recall_score,confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE
import pickle


dataframe = pd.read_csv("diabetes_prediction_dataset.csv")
print(dataframe.columns)

dataframe["age"]=dataframe["age"].replace(0,dataframe["age"].median())
dataframe["bmi"]=dataframe["bmi"].replace(0,dataframe["bmi"].median())
dataframe["HbA1c_level"]=dataframe["HbA1c_level"].replace(0,dataframe["HbA1c_level"].median())
dataframe["blood_glucose_level"]=dataframe["blood_glucose_level"].replace(0,dataframe["blood_glucose_level"].median())

x = dataframe.drop(columns=['gender', 'diabetes','smoking_history'], axis=1)
y = dataframe['diabetes']

cols = ['age', 'hypertension', 'heart_disease','bmi', 'HbA1c_level', 'blood_glucose_level']
for col in cols:
    Q1 = x[col].quantile(0.25)
    Q3 = x[col].quantile(0.75)
    IQR = Q3 - Q1
    upper_bound = Q3 + 1.5 * IQR
    lower_bound = Q1 - 1.5 * IQR
    mask = (x[col]>= lower_bound) & (x[col]<=upper_bound)
x_updated = x[mask]
y_updated = y[mask]

scaler = StandardScaler()
x_scaled = scaler.fit_transform(x_updated)
x_scaled = pd.DataFrame(x_scaled, columns=cols)

X_train,X_test,Y_train,Y_test = train_test_split(x_scaled,y_updated,test_size=0.33,random_state=40)


smote = SMOTE(random_state=42)
X_train_resampled, Y_train_resampled = smote.fit_resample(X_train, Y_train)

model = LogisticRegression(
    class_weight='balanced',
    max_iter=1000
)
model.fit(X_train_resampled,Y_train_resampled)
y_pred = model.predict(X_test)
print(confusion_matrix(Y_test, y_pred))
print(classification_report(Y_test, y_pred))

pickle.dump(model, open("diabetes_prediction_model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))
