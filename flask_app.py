from flask import Flask, render_template, request
import pickle

app = Flask(__name__)
dtc_model = pickle.load(open("dtc_trained_model.pkl","rb"))

@app.route("/",methods=["GET","POST"])
def predict_diabetes():
    if request.method =="GET":
        return render_template("diabetis_prediction.html")
    elif request.method =="POST":
        gender = int(request.form["gender"])
        age = int(request.form["age"])
        hypertension = int(request.form["hypertension"])
        heart_disease = int(request.form["heart_disease"])
        smoking_history = int(request.form["smoking_history"])
        bmi = float(request.form["bmi"])
        HbA1c_level = float(request.form["HbA1c_level"])
        blood_glucose_level = int(request.form["blood_glucose_level"])
        op_arr = dtc_model.predict([[gender,age,hypertension,heart_disease,smoking_history,bmi,HbA1c_level,blood_glucose_level]])
        op = op_arr[0]
        if op == 0:
            result ="person may be  diabetic"
        else:
            result ="person may not be diabetic"

        return render_template("diabetis_prediction.html",prediction = result)

if __name__ =="__main__":
    app.run(debug=True)

    
