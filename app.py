import os
import warnings

# Suppress TensorFlow CPU optimization logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # 0=all, 1=info, 2=warning, 3=error

# Suppress other warnings
warnings.filterwarnings('ignore')


from flask import Flask, request, jsonify, render_template
import numpy as np
import tensorflow as tf
import joblib

app = Flask(__name__)

# Load model and scaler
model = tf.keras.models.load_model("C:/Users/Owner/Desktop/DOC/CODING BN/week 5/deeplearning_finalmission/titanic_nn_model.h5")
scaler = joblib.load("scaler.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get form data
        pclass = int(request.form["pclass"])
        sex = int(request.form["sex"])
        age = float(request.form["age"])
        sibsp = int(request.form["sibsp"])
        parch = int(request.form["parch"])

        # Prepare input
        features = np.array([[pclass, sex, age, sibsp, parch]])
        features_scaled = scaler.transform(features)

        # Predict
        prediction_prob = model.predict(features_scaled)[0][0]
        prediction = 1 if prediction_prob >= 0.5 else 0

        result = "Survived" if prediction == 1 else "Did Not Survive"
        return jsonify({
            "prediction": result,
            "probability": float(prediction_prob)
        })

    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)
