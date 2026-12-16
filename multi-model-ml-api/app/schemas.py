from pydantic import BaseModel
from typing import Dict, List
from typing import Union

Number = Union[int, float]

class Naloga4Request(BaseModel):
    features: Dict[str, Number]

class Naloga6Request(BaseModel):
    values: List[Number]

class Naloga5Request(BaseModel):
    image_base64: str

class PredictionResponse(BaseModel):
    prediction: Union[Number, str]
