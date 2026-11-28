from pathlib import Path
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).parent / "model.joblib"

app = FastAPI(
    title="Iris Species Prediction API",
    description="FastAPI ML microservice containerized with Docker and deployed to Hugging Face Spaces.",
    version="1.0.0",
)

model_bundle = None


def load_model_bundle():
    global model_bundle
    if not MODEL_PATH.exists():
        from train import train_and_save_model
        train_and_save_model(str(MODEL_PATH))
    model_bundle = joblib.load(MODEL_PATH)


load_model_bundle()


class IrisFeatures(BaseModel):
    sepal_length: float = Field(..., gt=0, description="Sepal length in cm")
    sepal_width: float = Field(..., gt=0, description="Sepal width in cm")
    petal_length: float = Field(..., gt=0, description="Petal length in cm")
    petal_width: float = Field(..., gt=0, description="Petal width in cm")

    model_config = {
        "json_schema_extra": {
            "example": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            }
        }
    }


class PredictionResponse(BaseModel):
    prediction: int
    species: str
    probabilities: dict[str, float]


@app.get("/")
def root():
    return {
        "message": "Iris Species Prediction API is running.",
        "docs_url": "/docs",
        "predict_endpoint": "/predict",
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model_bundle is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: IrisFeatures):
    if model_bundle is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    model = model_bundle["model"]
    target_names = model_bundle["target_names"]

    X = np.array(
        [[
            features.sepal_length,
            features.sepal_width,
            features.petal_length,
            features.petal_width,
        ]]
    )
    pred_idx = int(model.predict(X)[0])
    probs = model.predict_proba(X)[0]

    return PredictionResponse(
        prediction=pred_idx,
        species=target_names[pred_idx],
        probabilities={
            name: round(float(prob), 4)
            for name, prob in zip(target_names, probs)
        },
    )
