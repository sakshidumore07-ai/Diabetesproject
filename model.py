import pandas as pd
import pickle
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("diabetes_prediction_dataset.csv")


le = LabelEncoder()
categorical_columns = ["gender","smoking_history"]
for col in categorical_columns:
    df[col] = le.fit_transform(df[col])

df["age"]  = df["age"].astype(int)



X = df[["gender","age","hypertension","heart_disease","smoking_history","bmi","HbA1c_level","blood_glucose_level"]]


y = df["diabetes"]


dtc_model = DecisionTreeClassifier(random_state=65)

dtc_model.fit(X,y)

#pred = dtc_model.predict([[0,80,0,0,1,25.9,6.6,140]])
#print(pred)

model_file = open("dtc_trained_model.pkl","wb")
pickle.dump(dtc_model,model_file)
model_file.close()