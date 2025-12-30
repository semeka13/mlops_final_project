import time
from datetime import datetime
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from app.ml_service.schemas import (
    PredictRequest, PredictResponse, PredictionResult,
    HealthResponse, ReloadResponse, MetricsResponse
)
from app.ml_service.inference import get_predictor, init_predictor
from app.common.logging_config import get_logger

logger = get_logger("ml_service")


class Metrics:
    def __init__(self):
        self.start_time = time.time()
        self.requests = 0
        self.predictions = 0
        self.positive = 0
        self.negative = 0
        self.errors = 0
        self.total_time = 0.0

metrics = Metrics()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("starting ml service")
    if init_predictor():
        logger.info("model loaded ok")
    else:
        logger.warning("model not loaded")
    yield
    logger.info("shutting down")


app = FastAPI(
    title="Sentiment Analysis API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health():
    predictor = get_predictor()
    return HealthResponse(
        status="healthy" if predictor.is_loaded else "degraded",
        model_loaded=predictor._model is not None,
        vectorizer_loaded=predictor._vectorizer is not None,
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    start = time.time()
    metrics.requests += 1
    
    predictor = get_predictor()
    if not predictor.is_loaded:
        metrics.errors += 1
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if request.text:
        texts = [request.text]
    elif request.texts:
        texts = request.texts
    else:
        metrics.errors += 1
        raise HTTPException(status_code=400, detail="No text provided")
    
    try:
        preds = predictor.predict(texts)
        
        results = []
        for text, pred in zip(texts, preds):
            metrics.predictions += 1
            metrics.total_time += time.time() - start
            
            if pred.label == 1:
                metrics.positive += 1
            else:
                metrics.negative += 1
            
            results.append(PredictionResult(
                text=text,
                label=pred.label,
                label_name=pred.label_name,
                probability=round(pred.probability, 4),
                confidence=round(pred.confidence, 4),
            ))
        
        if request.save_to_db:
            try:
                from app.common.db import insert_predictions_batch
                db_data = [{'text': r.text, 'predicted_label': r.label, 
                           'predicted_proba': r.probability} for r in results]
                insert_predictions_batch(db_data, source=request.source)
            except Exception as e:
                logger.warning(f"db save failed: {e}")
        
        return PredictResponse(
            predictions=results,
            count=len(results),
            model_version=predictor.model_version,
        )
        
    except Exception as e:
        metrics.errors += 1
        logger.error(f"prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/reload_model", response_model=ReloadResponse)
async def reload_model():
    success, msg = get_predictor().reload_model()
    if not success:
        raise HTTPException(status_code=500, detail=msg)
    return ReloadResponse(success=True, message=msg)


@app.get("/metrics", response_model=MetricsResponse)
async def get_metrics():
    avg_time = (metrics.total_time / metrics.predictions * 1000) if metrics.predictions > 0 else 0
    return MetricsResponse(
        total_requests=metrics.requests,
        total_predictions=metrics.predictions,
        positive_predictions=metrics.positive,
        negative_predictions=metrics.negative,
        error_count=metrics.errors,
        avg_response_time_ms=round(avg_time, 2),
        uptime_seconds=round(time.time() - metrics.start_time, 2),
    )


@app.get("/")
async def root():
    return {"service": "Sentiment Analysis API", "docs": "/docs"}
