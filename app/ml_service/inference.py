import os
import pickle
import threading
from pathlib import Path
from typing import List, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime

from app.common.config import Config
from app.common.logging_config import get_logger

logger = get_logger("inference")


@dataclass
class PredictionOutput:
    label: int
    label_name: str
    probability: float
    confidence: float


class SentimentPredictor:
    LABELS = {0: "negative", 1: "positive"}
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self._model = None
        self._vectorizer = None
        self._lock = threading.RLock()
        self._version = "unknown"
    
    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._vectorizer is not None
    
    @property
    def model_version(self) -> str:
        return self._version
    
    def load_model(self) -> bool:
        with self._lock:
            try:
                model_path = self.config.model_path
                vec_path = self.config.vectorizer_path
                
                if not model_path.exists() or not vec_path.exists():
                    logger.error(f"files not found: {model_path}, {vec_path}")
                    return False
                
                logger.info(f"loading from {model_path}")
                with open(vec_path, 'rb') as f:
                    self._vectorizer = pickle.load(f)
                
                with open(model_path, 'rb') as f:
                    self._model = pickle.load(f)
                
                mtime = os.path.getmtime(model_path)
                self._version = datetime.fromtimestamp(mtime).strftime("%Y%m%d_%H%M%S")
                
                logger.info(f"loaded, version {self._version}")
                return True
                
            except Exception as e:
                logger.error(f"load failed: {e}")
                return False
    
    def reload_model(self) -> Tuple[bool, str]:
        logger.info("reloading model")
        
        old_model = self._model
        old_vec = self._vectorizer
        old_ver = self._version
        
        if self.load_model():
            return True, f"reloaded, version {self._version}"
        else:
            self._model = old_model
            self._vectorizer = old_vec
            self._version = old_ver
            return False, "reload failed"
    
    def predict(self, texts: List[str]) -> List[PredictionOutput]:
        if not self.is_loaded:
            raise RuntimeError("Model not loaded")
        
        with self._lock:
            X = self._vectorizer.transform(texts)
            labels = self._model.predict(X)
            probas = self._model.predict_proba(X)[:, 1]
            
            results = []
            for label, prob in zip(labels, probas):
                label = int(label)
                prob = float(prob)
                results.append(PredictionOutput(
                    label=label,
                    label_name=self.LABELS.get(label, "unknown"),
                    probability=prob,
                    confidence=abs(prob - 0.5) * 2
                ))
            
            return results


_predictor = None

def get_predictor() -> SentimentPredictor:
    global _predictor
    if _predictor is None:
        _predictor = SentimentPredictor()
    return _predictor

def init_predictor() -> bool:
    return get_predictor().load_model()
