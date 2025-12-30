import os
from pathlib import Path
from typing import Dict, Optional, Tuple
import yaml


class Config:
    _instance = None
    _config = {}
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._load_config()
        return cls._instance
    
    def _load_config(self):
        config_paths = [
            Path("/app/config.yaml"),
            Path(__file__).parent.parent.parent / "config.yaml",
            Path("config.yaml"),
        ]
        
        for path in config_paths:
            if path.exists():
                with open(path, 'r') as f:
                    self._config = yaml.safe_load(f)
                break
        else:
            self._config = self._default_config()
    
    def _default_config(self) -> Dict:
        return {
            'data': {
                'text_column': 'review_text',
                'label_column': 'class_index',
                'label_mapping': {1: 0, 2: 1},
                'sample_size': 100000,
                'test_size': 0.2,
                'random_state': 42,
            },
            'model': {
                'tfidf': {'max_features': 10000, 'ngram_range': [1, 2], 'min_df': 2, 'max_df': 0.95},
                'classifier': {'C': 1.0, 'max_iter': 1000, 'solver': 'lbfgs', 'n_jobs': -1},
            },
            'paths': {
                'data_dir': '/app/data',
                'models_dir': '/app/models',
                'raw_dir': '/app/data/raw',
                'train_file': 'train.csv',
                'model_file': 'model.pkl',
                'vectorizer_file': 'vectorizer.pkl',
            },
        }
    
    def _get_env(self, key: str, default: str) -> str:
        return os.environ.get(key, default)
    
    @property
    def text_column(self) -> str:
        return self._config.get('data', {}).get('text_column', 'review_text')
    
    @property
    def label_column(self) -> str:
        return self._config.get('data', {}).get('label_column', 'class_index')
    
    @property
    def label_mapping(self) -> Dict[int, int]:
        return self._config.get('data', {}).get('label_mapping', {1: 0, 2: 1})
    
    @property
    def sample_size(self) -> Optional[int]:
        return self._config.get('data', {}).get('sample_size', 100000)
    
    @property
    def test_size(self) -> float:
        return self._config.get('data', {}).get('test_size', 0.2)
    
    @property
    def random_state(self) -> int:
        return self._config.get('data', {}).get('random_state', 42)
    
    @property
    def tfidf_max_features(self) -> int:
        return self._config.get('model', {}).get('tfidf', {}).get('max_features', 10000)
    
    @property
    def tfidf_ngram_range(self) -> Tuple[int, int]:
        ngram = self._config.get('model', {}).get('tfidf', {}).get('ngram_range', [1, 2])
        return tuple(ngram)
    
    @property
    def tfidf_min_df(self) -> int:
        return self._config.get('model', {}).get('tfidf', {}).get('min_df', 2)
    
    @property
    def tfidf_max_df(self) -> float:
        return self._config.get('model', {}).get('tfidf', {}).get('max_df', 0.95)
    
    @property
    def classifier_c(self) -> float:
        return self._config.get('model', {}).get('classifier', {}).get('C', 1.0)
    
    @property
    def classifier_max_iter(self) -> int:
        return self._config.get('model', {}).get('classifier', {}).get('max_iter', 1000)
    
    @property
    def data_dir(self) -> Path:
        return Path(self._config.get('paths', {}).get('data_dir', '/app/data'))
    
    @property
    def models_dir(self) -> Path:
        return Path(self._config.get('paths', {}).get('models_dir', '/app/models'))
    
    @property
    def raw_dir(self) -> Path:
        return Path(self._config.get('paths', {}).get('raw_dir', '/app/data/raw'))
    
    @property
    def model_path(self) -> Path:
        return self.models_dir / self._config.get('paths', {}).get('model_file', 'model.pkl')
    
    @property
    def vectorizer_path(self) -> Path:
        return self.models_dir / self._config.get('paths', {}).get('vectorizer_file', 'vectorizer.pkl')
    
    @property
    def train_data_path(self) -> Path:
        return self.data_dir / self._config.get('paths', {}).get('train_file', 'train.csv')
    
    @property
    def db_host(self) -> str:
        return self._get_env('POSTGRES_HOST', 'postgres')
    
    @property
    def db_port(self) -> int:
        return int(self._get_env('POSTGRES_PORT', '5432'))
    
    @property
    def db_name(self) -> str:
        return self._get_env('POSTGRES_DB', 'sentiment_db')
    
    @property
    def db_user(self) -> str:
        return self._get_env('POSTGRES_USER', 'postgres')
    
    @property
    def db_password(self) -> str:
        return self._get_env('POSTGRES_PASSWORD', 'postgres')
    
    @property
    def db_url(self) -> str:
        return f"postgresql://{self.db_user}:{self.db_password}@{self.db_host}:{self.db_port}/{self.db_name}"
    
    @property
    def rabbitmq_host(self) -> str:
        return self._get_env('RABBITMQ_HOST', 'rabbitmq')
    
    @property
    def rabbitmq_port(self) -> int:
        return int(self._get_env('RABBITMQ_PORT', '5672'))
    
    @property
    def rabbitmq_user(self) -> str:
        return self._get_env('RABBITMQ_USER', 'guest')
    
    @property
    def rabbitmq_password(self) -> str:
        return self._get_env('RABBITMQ_PASSWORD', 'guest')
    
    @property
    def rabbitmq_queue_input(self) -> str:
        return 'reviews_input'
    
    @property
    def rabbitmq_queue_output(self) -> str:
        return 'reviews_scored'
    
    @property
    def ml_service_host(self) -> str:
        return self._get_env('ML_SERVICE_HOST', 'ml_service')
    
    @property
    def ml_service_port(self) -> int:
        return int(self._get_env('ML_SERVICE_PORT', '8000'))
    
    @property
    def ml_service_url(self) -> str:
        return f"http://{self.ml_service_host}:{self.ml_service_port}"


config = Config()
