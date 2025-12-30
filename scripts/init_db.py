
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import psycopg2
from app.common.config import Config
from app.common.logging_config import get_logger

logger = get_logger("init_db")


TABLES_SQL = """
CREATE TABLE IF NOT EXISTS predictions (
    id SERIAL PRIMARY KEY,
    created_at TIMESTAMP DEFAULT NOW(),
    text TEXT NOT NULL,
    predicted_label INT NOT NULL,
    predicted_proba FLOAT NOT NULL,
    source VARCHAR(20) DEFAULT 'api'
);

CREATE INDEX IF NOT EXISTS idx_predictions_created ON predictions(created_at);
CREATE INDEX IF NOT EXISTS idx_predictions_label ON predictions(predicted_label);

CREATE TABLE IF NOT EXISTS metrics_daily (
    date DATE PRIMARY KEY,
    total_predictions INT DEFAULT 0,
    positive_predictions INT DEFAULT 0,
    negative_predictions INT DEFAULT 0,
    avg_proba_positive FLOAT DEFAULT 0.0,
    negative_share FLOAT DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS model_metrics (
    id SERIAL PRIMARY KEY,
    trained_at TIMESTAMP DEFAULT NOW(),
    accuracy FLOAT NOT NULL,
    f1_score FLOAT NOT NULL,
    training_samples INT NOT NULL
);

CREATE TABLE IF NOT EXISTS raw_reviews (
    id SERIAL PRIMARY KEY,
    created_at TIMESTAMP DEFAULT NOW(),
    text TEXT NOT NULL,
    processed BOOLEAN DEFAULT FALSE
);

CREATE INDEX IF NOT EXISTS idx_raw_reviews_processed ON raw_reviews(processed);
"""


def wait_for_db(config, retries=30, delay=2):
    logger.info(f"waiting for postgres {config.db_host}:{config.db_port}")
    
    for i in range(retries):
        try:
            conn = psycopg2.connect(
                host=config.db_host, port=config.db_port,
                dbname=config.db_name, user=config.db_user, password=config.db_password
            )
            conn.close()
            logger.info("postgres ready")
            return True
        except psycopg2.OperationalError:
            logger.warning(f"not ready, retry {i+1}/{retries}")
            time.sleep(delay)
    
    return False


def create_tables(config):
    logger.info("creating tables")
    
    conn = psycopg2.connect(
        host=config.db_host, port=config.db_port,
        dbname=config.db_name, user=config.db_user, password=config.db_password
    )
    
    try:
        with conn.cursor() as cur:
            cur.execute(TABLES_SQL)
        conn.commit()
        logger.info("tables created")
    finally:
        conn.close()


def main():
    logger.info("init db starting")
    
    config = Config()
    
    if not wait_for_db(config):
        logger.error("could not connect to postgres")
        sys.exit(1)
    
    create_tables(config)
    
    logger.info("done")


if __name__ == "__main__":
    main()
