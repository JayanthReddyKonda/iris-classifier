import os
from typing import Dict
import joblib
import numpy as np
import asyncio
from fastapi import FastAPI, HTTPException
from backend.schemas import InputFeatures, PredictionResponse

from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = os.path.join(os.path.dirname(__file__), "iris_logistic.pkl")
    if not os.path.exists(model_path):
        raise RuntimeError(f"Model file not found: {model_path}")
    try:
        loop = asyncio.get_event_loop()
        app.state.model = await loop.run_in_executor(None, joblib.load, model_path)
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        raise RuntimeError(f"Failed to load model: {e}")
    yield

app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: InputFeatures) -> PredictionResponse:
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded on server")

    # Iris species mapping from sklearn.datasets.load_iris()
    iris_species = ["setosa", "versicolor", "virginica"]

    X = np.array([[features.sepal_length, features.sepal_width, features.petal_length, features.petal_width]])
    try:
        pred = model.predict(X)[0]
        # Map class index to species name if possible
        if hasattr(model, "classes_") and all(isinstance(c, (int, np.integer)) and 0 <= c < 3 for c in model.classes_):
            pred_label = iris_species[int(pred)]
        else:
            pred_label = str(pred)

        probs: Dict[str, float] = {}
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X)[0]
            if hasattr(model, "classes_") and all(isinstance(c, (int, np.integer)) and 0 <= c < 3 for c in model.classes_):
                classes = [iris_species[int(c)] for c in model.classes_]
            else:
                classes = list(map(str, model.classes_)) if hasattr(model, "classes_") else [f"class_{i}" for i in range(len(proba))]
            probs = {c: float(p) for c, p in zip(classes, proba)}
        return PredictionResponse(predicted_class=pred_label, probabilities=probs)
    except Exception as e:
        print(f"[ERROR] Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")
