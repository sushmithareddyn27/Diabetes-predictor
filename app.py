from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("diabetes_prediction_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    age = float(request.form["age"])
    hypertension = int(request.form["hypertension"])
    heart_disease = int(request.form["heart_disease"])
    bmi = float(request.form["bmi"])
    hba1c = float(request.form["hba1c"])
    glucose = float(request.form["glucose"])

    data = np.array([
        [age,
         hypertension,
         heart_disease,
         bmi,
         hba1c,
         glucose]
    ])

    data = scaler.transform(data)

    prediction = model.predict(data)[0]

    result = (
        "Diabetic"
        if prediction == 1
        else "Non-Diabetic"
    )

    return render_template(
        "result.html",
        prediction=result
    )

if __name__ == "__main__":
    app.run(debug=True)