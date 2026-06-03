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

#dataset 
dataframe = pd.read_csv("diabetes_prediction_dataset.csv")
# print(dataframe.head());
#print(dataframe.isnull().sum())
# print(dataframe.tail());
# print(dataframe.columns);
# plt.figure(figsize=(10,10))
# ax = sns.heatmap(dataframe.corr(numeric_only=True),annot=True)
# plt.savefig("correlation_coefficient.jpg")
# plt.show()
# g=sns.displot(dataframe.age)
# g.savefig("age_distribution.jpg")
# plt.show()

print(dataframe.columns)

dataframe["age"]=dataframe["age"].replace(0,dataframe["age"].median())
dataframe["bmi"]=dataframe["bmi"].replace(0,dataframe["bmi"].median())
dataframe["HbA1c_level"]=dataframe["HbA1c_level"].replace(0,dataframe["HbA1c_level"].median())
dataframe["blood_glucose_level"]=dataframe["blood_glucose_level"].replace(0,dataframe["blood_glucose_level"].median())

#box plot 
# plt.figure(figsize=(10,10))
# sns.boxplot(data=dataframe)
# plt.show()

#outlier detection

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
    #x[col] = np.where(x[col] > upper_bound, upper_bound, x[col])
x_updated = x[mask]
y_updated = y[mask]

# print(x.shape)
# print(x_updated.shape)

scaler = StandardScaler()
x_scaled = scaler.fit_transform(x_updated)
x_scaled = pd.DataFrame(x_scaled, columns=cols)

# fig,ax = plt.subplots(figsize=(10,10))
# sns.boxplot(data = x_scaled,ax=ax)
# plt.show()

X_train,X_test,Y_train,Y_test = train_test_split(x_scaled,y_updated,test_size=0.33,random_state=40)


smote = SMOTE(random_state=42)
X_train_resampled, Y_train_resampled = smote.fit_resample(X_train, Y_train)
# print(X_train.shape)
# print(X_test.shape)

# print(Y_train.value_counts())

#resampling the data in video refer later

model = LogisticRegression(
    class_weight='balanced',
    max_iter=1000
)
model.fit(X_train_resampled,Y_train_resampled)
y_pred = model.predict(X_test)
# print(accuracy_score(Y_test,y_pred))
# print(recall_score(Y_test,y_pred))
print(confusion_matrix(Y_test, y_pred))
print(classification_report(Y_test, y_pred))

pickle.dump(model, open("diabetes_prediction_model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))