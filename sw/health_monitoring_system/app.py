# app.py

from flask import Flask, render_template, request
import numpy as np
import joblib
import random

app = Flask(__name__)

model = joblib.load('health_model.pkl')

# Simulated Real-Time Sensor Data (Edge Layer)
def generate_sensor_data():
    return {
        "heart_rate": random.randint(60, 140),
        "bp_systolic": random.randint(90, 180),
        "oxygen": random.randint(85, 100),
        "temperature": round(random.uniform(97, 103), 1)
    }

@app.route("/", methods=["GET", "POST"])
def index():
    data = generate_sensor_data()

    features = np.array([[ 
        data["heart_rate"],
        data["bp_systolic"],
        data["oxygen"],
        data["temperature"]
    ]])

    prediction = model.predict(features)[0]

    status = "CRITICAL ⚠️" if prediction == 1 else "NORMAL ✅"

    return render_template("index.html", data=data, status=status)

if __name__ == "__main__":
    app.run(debug=True)