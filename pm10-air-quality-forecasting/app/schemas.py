from pydantic import BaseModel
from typing import List, Dict, Any

class PredictRequest(BaseModel):
    records: List[Dict[str, Any]]

class PredictionResponse(BaseModel):
    prediction: float
