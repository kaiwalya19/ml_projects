from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
from src.models.predict import predict

app = FastAPI()

# Define input schema
class InputData(BaseModel):
    data: List[List[float]]

@app.get("/")
def home():
    return {"message": "Iris Model API running"}

@app.post("/predict")
def get_prediction(input: InputData):
    preds = predict(input.data)
    return {"prediction": preds}