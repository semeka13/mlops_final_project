import contextlib
from datetime import date
from typing import Optional, List, Dict, Any, Generator

import psycopg2
from psycopg2.extras import RealDictCursor

from app.common.config import config
from app.common.logging_config import get_logger

logger = get_logger("db")


def get_connection():
    return psycopg2.connect(
        host=config.db_host,
        port=config.db_port,
        dbname=config.db_name,
        user=config.db_user,
        password=config.db_password,
    )


@contextlib.contextmanager
def get_cursor(dict_cursor: bool = False) -> Generator:
    conn = get_connection()
    cursor_factory = RealDictCursor if dict_cursor else None
    try:
        with conn.cursor(cursor_factory=cursor_factory) as cursor:
            yield cursor
            conn.commit()
    except Exception as e:
        conn.rollback()
        logger.error(f"DB error: {e}")
        raise
    finally:
        conn.close()


def insert_prediction(text: str, label: int, proba: float, source: str = "api") -> int:
    with get_cursor() as cursor:
        cursor.execute(
            """INSERT INTO predictions (text, predicted_label, predicted_proba, source)
               VALUES (%s, %s, %s, %s) RETURNING id""",
            (text, label, proba, source)
        )
        return cursor.fetchone()[0]


def insert_predictions_batch(predictions: List[Dict], source: str = "batch") -> int:
    if not predictions:
        return 0
    
    with get_cursor() as cursor:
        values = [(p['text'], p['predicted_label'], p['predicted_proba'], source) for p in predictions]
        cursor.executemany(
            """INSERT INTO predictions (text, predicted_label, predicted_proba, source)
               VALUES (%s, %s, %s, %s)""",
            values
        )
        return len(values)


def get_predictions(start_date: Optional[date] = None, end_date: Optional[date] = None, 
                    limit: int = 1000) -> List[Dict]:
    with get_cursor(dict_cursor=True) as cursor:
        query = "SELECT * FROM predictions WHERE 1=1"
        params = []
        
        if start_date:
            query += " AND created_at >= %s"
            params.append(start_date)
        if end_date:
            query += " AND created_at < %s"
            params.append(end_date)
        
        query += " ORDER BY created_at DESC LIMIT %s"
        params.append(limit)
        
        cursor.execute(query, params)
        return [dict(row) for row in cursor.fetchall()]


def get_daily_metrics(start_date: Optional[date] = None, end_date: Optional[date] = None) -> List[Dict]:
    with get_cursor(dict_cursor=True) as cursor:
        query = "SELECT * FROM metrics_daily WHERE 1=1"
        params = []
        
        if start_date:
            query += " AND date >= %s"
            params.append(start_date)
        if end_date:
            query += " AND date <= %s"
            params.append(end_date)
        
        query += " ORDER BY date DESC"
        cursor.execute(query, params)
        return [dict(row) for row in cursor.fetchall()]


def aggregate_daily_metrics(target_date: Optional[date] = None) -> Dict:
    if target_date is None:
        target_date = date.today()
    
    with get_cursor() as cursor:
        cursor.execute("""
            SELECT 
                COUNT(*) as total,
                SUM(CASE WHEN predicted_label = 1 THEN 1 ELSE 0 END) as positive,
                SUM(CASE WHEN predicted_label = 0 THEN 1 ELSE 0 END) as negative,
                AVG(CASE WHEN predicted_label = 1 THEN predicted_proba END) as avg_proba
            FROM predictions WHERE DATE(created_at) = %s
        """, (target_date,))
        
        row = cursor.fetchone()
        total = row[0] or 0
        positive = row[1] or 0
        negative = row[2] or 0
        avg_proba = row[3] or 0.0
        neg_share = negative / total if total > 0 else 0.0
        
        cursor.execute("""
            INSERT INTO metrics_daily (date, total_predictions, positive_predictions, 
                                       negative_predictions, avg_proba_positive, negative_share)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (date) DO UPDATE SET
                total_predictions = EXCLUDED.total_predictions,
                positive_predictions = EXCLUDED.positive_predictions,
                negative_predictions = EXCLUDED.negative_predictions,
                avg_proba_positive = EXCLUDED.avg_proba_positive,
                negative_share = EXCLUDED.negative_share
        """, (target_date, total, positive, negative, avg_proba, neg_share))
        
        return {'date': target_date, 'total': total, 'positive': positive, 
                'negative': negative, 'negative_share': neg_share}


def insert_model_metrics(accuracy: float, f1: float, samples: int) -> int:
    with get_cursor() as cursor:
        cursor.execute(
            """INSERT INTO model_metrics (accuracy, f1_score, training_samples)
               VALUES (%s, %s, %s) RETURNING id""",
            (accuracy, f1, samples)
        )
        return cursor.fetchone()[0]


def get_prediction_summary(days: int = 7) -> Dict:
    with get_cursor() as cursor:
        cursor.execute("""
            SELECT COUNT(*) as total,
                   SUM(CASE WHEN predicted_label = 1 THEN 1 ELSE 0 END) as positive,
                   SUM(CASE WHEN predicted_label = 0 THEN 1 ELSE 0 END) as negative
            FROM predictions
            WHERE created_at >= NOW() - INTERVAL '%s days'
        """, (days,))
        
        row = cursor.fetchone()
        total = row[0] or 0
        positive = row[1] or 0
        negative = row[2] or 0
        
        return {
            'total': total,
            'positive': positive,
            'negative': negative,
            'negative_share': (negative / total * 100) if total > 0 else 0,
        }
