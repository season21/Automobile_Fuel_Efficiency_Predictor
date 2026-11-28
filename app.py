import math
import os

import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request


app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "mpg_model.h5")

try:
    model = tf.keras.models.load_model(MODEL_PATH)
except Exception as exc:
    raise RuntimeError(f"Could not load the fuel-efficiency model at {MODEL_PATH}: {exc}") from exc

# This project currently saves hpmodel, which was trained with horsepower only.
if len(model.input_shape) != 2 or model.input_shape[-1] != 1:
    raise RuntimeError(
        f"Expected a one-feature horsepower model, but the model input shape is {model.input_shape}."
    )


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    raw_horsepower = request.form.get("horsepower", "").strip()
    try:
        horsepower = float(raw_horsepower)
    except ValueError:
        return render_template(
            "index.html", error_text="Enter a valid horsepower value."
        ), 400

    if not math.isfinite(horsepower) or horsepower <= 0:
        return render_template(
            "index.html", error_text="Horsepower must be a positive number."
        ), 400

    features = np.asarray([[horsepower]], dtype=np.float32)
    prediction = model.predict(features, verbose=0)
    mpg = float(np.asarray(prediction).reshape(-1)[0])

    return render_template("index.html", prediction_text=f"Predicted MPG: {mpg:.2f}")


if __name__ == "__main__":
    app.run(debug=True)
