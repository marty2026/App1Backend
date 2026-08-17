from pydantic import BaseModel
from typing import List, Optional

class PropertyFeatures(BaseModel):
    square_footage: float
    bedrooms: int
    bathrooms: float
    year_built: int
    lot_size: float
    distance_to_city_center: float
    school_rating: float

class PredictionResponse(BaseModel):
    price: float

class HistoryEntry(BaseModel):
    id: int
    features: PropertyFeatures
    price: float
    timestamp: str