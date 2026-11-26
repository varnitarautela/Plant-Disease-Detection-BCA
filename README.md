
# Plant Disease Detection System

## Project Overview
This project uses Machine Learning and Deep Learning
to identify diseases in tomato plant leaves from images.

## Technologies Used
- Python
- TensorFlow and Keras
- Flask
- NumPy
- Pillow
- Convolutional Neural Network (CNN)

## Supported Disease Classes
1. Tomato Bacterial Spot
2. Tomato Early Blight
3. Tomato Late Blight
4. Tomato Healthy

## Model Details
- Input image size: 128 × 128
- Model format: Keras (.keras)
- Dataset: PlantVillage

## Backend Features
- Image upload through Flask API
- Image preprocessing
- Disease prediction
- Confidence score generation
- JSON response

## API Endpoints

### GET /
Checks whether the API is running.

### POST /predict
Accepts a leaf image and returns the predicted disease
and confidence percentage.

## Project Structure

Plant_Disease_Detection/
- model/
  - final_plant_disease_model.keras
  - class_names.json
- api.py
- app.py
- requirements.txt
- README.md
- .gitignore

## Installation

Install the required packages:

pip install -r requirements.txt

## Note
The API requires an API_TOKEN environment variable.
The trained model and API source code are maintained
separately from the frontend application.
