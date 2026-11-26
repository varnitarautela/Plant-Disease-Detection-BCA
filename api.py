
import os
import json
import numpy as np
import tensorflow as tf

from flask import Flask, request, jsonify
from PIL import Image

app = Flask(__name__)

# File locations
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(
    BASE_DIR, "model", "final_plant_disease_model.keras"
)
CLASS_PATH = os.path.join(
    BASE_DIR, "model", "class_names.json"
)

# Load trained model
model = tf.keras.models.load_model(MODEL_PATH)

# Load disease classes
with open(CLASS_PATH, "r") as file:
    class_names = json.load(file)

# Read private API token from environment
API_TOKEN = os.environ.get("API_TOKEN")

if not API_TOKEN:
    raise RuntimeError("Please configure the API_TOKEN environment variable.")

app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024


@app.route("/")
def home():
    return jsonify({
        "message": "Plant Disease Detection API",
        "status": "Running successfully"
    })


@app.route("/predict", methods=["POST"])
def predict():

    if request.headers.get("Authorization") != f"Bearer {API_TOKEN}":
        return jsonify({"error": "Unauthorized access"}), 401

    if "file" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    try:
        image = Image.open(
            request.files["file"].stream
        ).convert("RGB")

        image = image.resize((128, 128))

        img_array = np.array(image, dtype=np.float32)
        img_array = np.expand_dims(img_array, axis=0)

        predictions = model.predict(img_array, verbose=0)

        index = int(np.argmax(predictions[0]))

        return jsonify({
            "prediction": class_names[index],
            "confidence": round(
                float(predictions[0][index]) * 100, 2
            ),
            "status": "success"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=False, port=5000)
