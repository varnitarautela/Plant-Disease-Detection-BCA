from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import json
import os
from PIL import Image
from werkzeug.utils import secure_filename

app = Flask(__name__)

# Load trained model
model = tf.keras.models.load_model(
    "model/final_plant_disease_model.keras"
)

# Load disease names
with open("model/class_names.json", "r") as file:
    class_names = json.load(file)

# Upload folder
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    if "file" not in request.files:
        return render_template("index.html", error="Please select an image.")

    file = request.files["file"]

    if file.filename == "":
        return render_template("index.html", error="No image selected.")

    try:
        image = Image.open(file.stream).convert("RGB")
        image = image.resize((128, 128))

        img_array = np.array(image)
        img_array = np.expand_dims(img_array, axis=0)
        
        predictions = model.predict(img_array)

        predicted_index = np.argmax(predictions[0])
        prediction = class_names[predicted_index]
        confidence = float(predictions[0][predicted_index]) * 100
        print("PREDICTION:", prediction)
        print("CONFIDENCE:", confidence)
        filename = secure_filename(file.filename)
        image_path = os.path.join(
            app.config["UPLOAD_FOLDER"], filename
        )
        image.save(image_path)

        return render_template(
            "index.html",
            prediction=prediction,
            confidence=round(confidence, 2),
            image_path="uploads/" + filename
        )

    except Exception as e:
        return render_template("index.html", error=str(e))


if __name__ == "__main__":
    app.run(debug=True)
    