import joblib
import numpy as np
import os

MODEL_PATH = os.path.join("models", "model.joblib")


import mlflow.pyfunc

MODEL_URI = "runs:/7fd0c50304b94341b300f0f01e2220bf/model"  # replace with actual run id

def load_model():
    return mlflow.pyfunc.load_model(MODEL_URI)

def load_model_local():
    """
    Load trained model from disk
    """
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model not found. Train the model first.")

    model = joblib.load(MODEL_PATH)
    return model


def preprocess_input(data):
    """
    Convert input into numpy array and validate shape
    """
    arr = np.array(data)

    if len(arr.shape) != 2:
        raise ValueError("Input must be 2D list like [[...]]")

    return arr


def predict(data):
    model = load_model()
    processed_data = preprocess_input(data)
    preds = model.predict(processed_data)

    labels = ["setosa", "versicolor", "virginica"]
    result = [labels[p] for p in preds]

    return result