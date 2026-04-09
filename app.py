from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load('model/traffic_model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    time = request.form['time']   
    hour = int(time.split(":")[0])
    day = int(request.form['day'])
    weather = int(request.form['weather'])

    prediction = model.predict([[hour, day, weather]])

    levels = ["Low Traffic 🟢", "Medium Traffic 🟡", "High Traffic 🔴"]

    return render_template('index.html', result=levels[prediction[0]])

if __name__ == "__main__":
    app.run(debug=True)