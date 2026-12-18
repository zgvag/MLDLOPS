
from typing import Any
import os
import pickle
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Bank Churn ML API")
model = None

class PredictionRequest(BaseModel):
    data: list[dict[str, Any]]

def load_model(path):
    global model
    with open(path, "rb") as file:
        model = pickle.load(file)
    return model

@app.on_event("startup")
def startup():
    model_path = os.getenv("MODEL_PATH", "artifacts/model.pkl")
    if os.path.exists(model_path):
        load_model(model_path)

@app.post("/predict")
def predict(request: PredictionRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    try:
        df = pd.DataFrame(request.data)
        predictions = model.predict(df)
        return {"predictions": list(predictions)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
