from datetime import datetime, timedelta
import os
import glob
import logging

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.utils.dates import days_ago

logger = logging.getLogger(__name__)

default_args = {
    'owner': 'airflow',
    'retries': 2,
    'retry_delay': timedelta(minutes=5),
}


def process_csv_files(**ctx):
    import pandas as pd
    import requests
    
    raw_dir = os.environ.get('RAW_DATA_DIR', '/app/data/raw')
    ml_url = os.environ.get('ML_SERVICE_URL', 'http://ml_service:8000')
    
    csv_files = glob.glob(f"{raw_dir}/*.csv")
    if not csv_files:
        logger.info("No CSV files to process")
        return {"files": 0, "predictions": 0}
    
    total = 0
    for f in csv_files:
        logger.info(f"Processing {f}")
        try:
            df = pd.read_csv(f)
            
            text_col = next((c for c in ['text', 'review_text', 'review'] if c in df.columns), None)
            if not text_col:
                continue
            
            texts = df[text_col].dropna().tolist()
            
            for i in range(0, len(texts), 100):
                batch = texts[i:i+100]
                try:
                    r = requests.post(f"{ml_url}/predict",
                                     json={"texts": batch, "save_to_db": True, "source": "batch"},
                                     timeout=60)
                    r.raise_for_status()
                    total += len(batch)
                except Exception as e:
                    logger.error(f"Error: {e}")
            
            os.makedirs(f"{raw_dir}/processed", exist_ok=True)
            os.rename(f, f"{raw_dir}/processed/{datetime.now():%Y%m%d_%H%M%S}_{os.path.basename(f)}")
            
        except Exception as e:
            logger.exception(f"Error processing {f}: {e}")
    
    return {"files": len(csv_files), "predictions": total}


def aggregate_metrics(**ctx):
    import psycopg2
    from datetime import date
    
    db = {
        'host': os.environ.get('POSTGRES_HOST', 'postgres'),
        'port': os.environ.get('POSTGRES_PORT', '5432'),
        'dbname': os.environ.get('POSTGRES_DB', 'sentiment_db'),
        'user': os.environ.get('POSTGRES_USER', 'postgres'),
        'password': os.environ.get('POSTGRES_PASSWORD', 'postgres'),
    }
    
    target = ctx.get('ds')
    if target:
        target = datetime.strptime(target, '%Y-%m-%d').date()
    else:
        target = date.today() - timedelta(days=1)
    
    logger.info(f"Aggregating for {target}")
    
    conn = psycopg2.connect(**db)
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT COUNT(*), 
                       SUM(CASE WHEN predicted_label=1 THEN 1 ELSE 0 END),
                       SUM(CASE WHEN predicted_label=0 THEN 1 ELSE 0 END),
                       AVG(CASE WHEN predicted_label=1 THEN predicted_proba END)
                FROM predictions WHERE DATE(created_at) = %s
            """, (target,))
            
            total, pos, neg, avg = cur.fetchone()
            total = total or 0
            pos = pos or 0
            neg = neg or 0
            avg = avg or 0.0
            neg_share = neg / total if total > 0 else 0.0
            
            cur.execute("""
                INSERT INTO metrics_daily (date, total_predictions, positive_predictions,
                                          negative_predictions, avg_proba_positive, negative_share)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (date) DO UPDATE SET
                    total_predictions = EXCLUDED.total_predictions,
                    positive_predictions = EXCLUDED.positive_predictions,
                    negative_predictions = EXCLUDED.negative_predictions,
                    avg_proba_positive = EXCLUDED.avg_proba_positive,
                    negative_share = EXCLUDED.negative_share
            """, (target, total, pos, neg, avg, neg_share))
            
            conn.commit()
            logger.info(f"Metrics: total={total}, pos={pos}, neg={neg}")
            
    finally:
        conn.close()


with DAG(
    'batch_inference_dag',
    default_args=default_args,
    description='Batch inference and metrics aggregation',
    schedule_interval='0 2 * * *',
    start_date=days_ago(1),
    catchup=False,
    tags=['sentiment', 'batch'],
) as dag:
    
    process_task = PythonOperator(
        task_id='process_csv',
        python_callable=process_csv_files,
    )
    
    aggregate_task = PythonOperator(
        task_id='aggregate_metrics',
        python_callable=aggregate_metrics,
    )
    
    process_task >> aggregate_task
