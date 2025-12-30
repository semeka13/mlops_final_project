from typing import List, Optional
from datetime import datetime
from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    text: Optional[str] = None
    texts: Optional[List[str]] = None
    save_to_db: bool = True
    source: str = "api"


class PredictionResult(BaseModel):
    text: str
    label: int
    label_name: str
    probability: float
    confidence: float


class PredictResponse(BaseModel):
    predictions: List[PredictionResult]
    count: int
    model_version: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    vectorizer_loaded: bool
    timestamp: datetime = Field(default_factory=datetime.now)


class ReloadResponse(BaseModel):
    success: bool
    message: str


class MetricsResponse(BaseModel):
    total_requests: int
    total_predictions: int
    positive_predictions: int
    negative_predictions: int
    error_count: int
    avg_response_time_ms: float
    uptime_seconds: float
