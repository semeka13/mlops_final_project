from datetime import datetime, timedelta
import os
import logging

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.utils.dates import days_ago

logger = logging.getLogger(__name__)

default_args = {
    'owner': 'airflow',
    'retries': 1,
    'retry_delay': timedelta(minutes=10),
}


def train_model(**ctx):
    import pickle
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, f1_score
    import time
    
    data_path = os.environ.get('TRAIN_DATA_PATH', '/app/data/train.csv')
    models_dir = os.environ.get('MODELS_DIR', '/app/models')
    text_col = os.environ.get('TEXT_COLUMN', 'review_text')
    label_col = os.environ.get('LABEL_COLUMN', 'class_index')
    sample_size = int(os.environ.get('SAMPLE_SIZE', '100000'))
    
    logger.info(f"Training from {data_path}, sample: {sample_size}")
    start = time.time()
    
    df = pd.read_csv(data_path)
    df = df[[text_col, label_col]].copy()
    df.columns = ['text', 'label']
    df['label'] = df['label'].map({1: 0, 2: 1})
    df = df.dropna()
    
    if sample_size < len(df):
        df = df.sample(n=sample_size, random_state=42)
    
    X_train, X_test, y_train, y_test = train_test_split(
        df['text'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
    )
    
    vec = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), min_df=2, max_df=0.95)
    X_train_vec = vec.fit_transform(X_train)
    X_test_vec = vec.transform(X_test)
    
    clf = LogisticRegression(C=1.0, max_iter=1000, solver='lbfgs', n_jobs=-1, random_state=42)
    clf.fit(X_train_vec, y_train)
    
    y_pred = clf.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    logger.info(f"Accuracy: {acc:.4f}, F1: {f1:.4f}")
    
    os.makedirs(models_dir, exist_ok=True)
    with open(f"{models_dir}/vectorizer.pkl", 'wb') as f:
        pickle.dump(vec, f)
    with open(f"{models_dir}/model.pkl", 'wb') as f:
        pickle.dump(clf, f)
    
    logger.info(f"Done in {time.time()-start:.1f}s")
    
    ctx['ti'].xcom_push(key='metrics', value={'accuracy': acc, 'f1': f1, 'samples': len(X_train)})
    return {'accuracy': acc, 'f1': f1}


def save_metrics(**ctx):
    import psycopg2
    
    db = {
        'host': os.environ.get('POSTGRES_HOST', 'postgres'),
        'port': os.environ.get('POSTGRES_PORT', '5432'),
        'dbname': os.environ.get('POSTGRES_DB', 'sentiment_db'),
        'user': os.environ.get('POSTGRES_USER', 'postgres'),
        'password': os.environ.get('POSTGRES_PASSWORD', 'postgres'),
    }
    
    metrics = ctx['ti'].xcom_pull(task_ids='train_model', key='metrics')
    if not metrics:
        logger.warning("No metrics")
        return
    
    conn = psycopg2.connect(**db)
    try:
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO model_metrics (accuracy, f1_score, training_samples)
                VALUES (%s, %s, %s)
            """, (metrics['accuracy'], metrics['f1'], metrics['samples']))
        conn.commit()
        logger.info("Metrics saved")
    finally:
        conn.close()


def reload_model(**ctx):
    import requests
    import time
    
    ml_url = os.environ.get('ML_SERVICE_URL', 'http://ml_service:8000')
    
    time.sleep(2)
    
    logger.info(f"Reloading model at {ml_url}")
    
    r = requests.post(f"{ml_url}/reload_model", timeout=60)
    r.raise_for_status()
    
    result = r.json()
    logger.info(f"Reload: {result}")
    
    if not result.get('success'):
        raise Exception(f"Reload failed: {result}")


with DAG(
    'retrain_model_dag',
    default_args=default_args,
    description='Model retraining',
    schedule_interval='0 0 * * 0',
    start_date=days_ago(1),
    catchup=False,
    tags=['sentiment', 'training'],
) as dag:
    
    train_task = PythonOperator(
        task_id='train_model',
        python_callable=train_model,
    )
    
    save_task = PythonOperator(
        task_id='save_metrics',
        python_callable=save_metrics,
    )
    
    reload_task = PythonOperator(
        task_id='reload_model',
        python_callable=reload_model,
    )
    
    train_task >> save_task >> reload_task
