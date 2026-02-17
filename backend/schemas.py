from pydantic import BaseModel, Field
from typing import Dict


class InputFeatures(BaseModel):
    sepal_length: float = Field(..., gt=0)
    sepal_width: float = Field(..., gt=0)
    petal_length: float = Field(..., gt=0)
    petal_width: float = Field(..., gt=0)


class PredictionResponse(BaseModel):
    predicted_class: str
    probabilities: Dict[str, float]

