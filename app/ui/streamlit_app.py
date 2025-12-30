import sys
from pathlib import Path
from datetime import datetime, timedelta
import json

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import streamlit as st
import pandas as pd
import requests
import pika
import psycopg2
from psycopg2.extras import RealDictCursor
import plotly.express as px
import plotly.graph_objects as go

from app.common.config import Config

st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="",
    layout="wide"
)

config = Config()


def get_db():
    return psycopg2.connect(
        host=config.db_host, port=config.db_port,
        dbname=config.db_name, user=config.db_user, password=config.db_password
    )


def call_api(text):
    r = requests.post(
        f"{config.ml_service_url}/predict",
        json={"text": text, "save_to_db": True, "source": "ui"},
        timeout=30
    )
    r.raise_for_status()
    return r.json()


def send_to_queue(texts):
    creds = pika.PlainCredentials(config.rabbitmq_user, config.rabbitmq_password)
    conn = pika.BlockingConnection(pika.ConnectionParameters(
        host=config.rabbitmq_host, port=config.rabbitmq_port, credentials=creds
    ))
    ch = conn.channel()
    ch.queue_declare(queue=config.rabbitmq_queue_input, durable=True)
    
    for text in texts:
        ch.basic_publish(
            exchange='', routing_key=config.rabbitmq_queue_input,
            body=json.dumps({"text": text}),
            properties=pika.BasicProperties(delivery_mode=2)
        )
    
    conn.close()
    return len(texts)


def get_sample_reviews(n=10):
    try:
        path = config.train_data_path
        if not path.exists():
            path = Path("data/train.csv")
        if path.exists():
            df = pd.read_csv(path, nrows=5000)
            col = config.text_column
            if col in df.columns:
                return df[col].dropna().sample(min(n, len(df))).tolist()
    except:
        pass
    
    return [
        "Great product, love it!",
        "Terrible quality, waste of money.",
        "It's okay, nothing special.",
        "Amazing! Highly recommended.",
        "Very disappointed with this purchase.",
    ][:n]


st.sidebar.title("Sentiment Analysis")
st.sidebar.markdown("---")

page = st.sidebar.radio("Страница", ["Предсказание", "Batch отправка", "Аналитика"])

st.sidebar.markdown("---")
st.sidebar.markdown("**Статус сервисов:**")

try:
    r = requests.get(f"{config.ml_service_url}/health", timeout=3)
    if r.json().get('model_loaded'):
        st.sidebar.success("ML API - ok")
    else:
        st.sidebar.warning("ML API - no model")
except:
    st.sidebar.error("ML API - error")

try:
    get_db().close()
    st.sidebar.success("PostgreSQL - ok")
except:
    st.sidebar.error("PostgreSQL - error")


if page == "Предсказание":
    st.title("Анализ тональности текста")
    
    text = st.text_area("Введите текст отзыва:", height=150)
    
    if st.button("Анализировать", type="primary"):
        if text.strip():
            with st.spinner("Анализ..."):
                try:
                    result = call_api(text)
                    pred = result['predictions'][0]
                    
                    col1, col2, col3 = st.columns(3)
                    
                    label_text = "POSITIVE" if pred['label'] == 1 else "NEGATIVE"
                    color = "green" if pred['label'] == 1 else "red"
                    
                    col1.markdown(f"### {label_text}")
                    col2.metric("Вероятность", f"{pred['probability']:.1%}")
                    col3.metric("Уверенность", f"{pred['confidence']:.1%}")
                    
                    fig = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=pred['probability'] * 100,
                        title={'text': "Sentiment Score"},
                        gauge={
                            'axis': {'range': [0, 100]},
                            'bar': {'color': color},
                            'steps': [
                                {'range': [0, 30], 'color': "#ffcccb"},
                                {'range': [30, 70], 'color': "#ffffcc"},
                                {'range': [70, 100], 'color': "#ccffcc"}
                            ]
                        }
                    ))
                    fig.update_layout(height=300)
                    st.plotly_chart(fig, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"Ошибка: {e}")
        else:
            st.warning("Введите текст")


elif page == "Batch отправка":
    st.title("Отправка в очередь")
    st.markdown("Отправка отзывов в RabbitMQ для асинхронной обработки.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Случайные отзывы")
        n = st.slider("Количество", 1, 30, 10)
        
        if st.button("Отправить случайные"):
            try:
                samples = get_sample_reviews(n)
                count = send_to_queue(samples)
                st.success(f"Отправлено {count} отзывов")
                
                with st.expander("Просмотр"):
                    for i, t in enumerate(samples, 1):
                        st.text(f"{i}. {t[:80]}...")
            except Exception as e:
                st.error(f"Ошибка: {e}")
    
    with col2:
        st.subheader("Свои отзывы")
        custom = st.text_area("По одному на строку:", height=200)
        
        if st.button("Отправить свои"):
            lines = [l.strip() for l in custom.split('\n') if l.strip()]
            if lines:
                try:
                    count = send_to_queue(lines)
                    st.success(f"Отправлено {count} отзывов")
                except Exception as e:
                    st.error(f"Ошибка: {e}")
            else:
                st.warning("Нет отзывов")


elif page == "Аналитика":
    st.title("Аналитика предсказаний")
    
    col1, col2 = st.columns(2)
    start_date = col1.date_input("С", datetime.now().date() - timedelta(days=30))
    end_date = col2.date_input("По", datetime.now().date())
    
    try:
        conn = get_db()
        
        cur = conn.cursor()
        cur.execute("""
            SELECT COUNT(*), 
                   SUM(CASE WHEN predicted_label=1 THEN 1 ELSE 0 END),
                   SUM(CASE WHEN predicted_label=0 THEN 1 ELSE 0 END)
            FROM predictions WHERE created_at >= %s AND created_at < %s
        """, (start_date, end_date + timedelta(days=1)))
        total, pos, neg = cur.fetchone()
        total = total or 0
        pos = pos or 0
        neg = neg or 0
        
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Всего", total)
        c2.metric("Позитивных", pos)
        c3.metric("Негативных", neg)
        c4.metric("% негативных", f"{neg/total*100:.1f}%" if total else "0%")
        
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Распределение")
            if total > 0:
                fig = px.pie(
                    values=[pos, neg], names=['Positive', 'Negative'],
                    color_discrete_sequence=['#28a745', '#dc3545']
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Нет данных")
        
        with col2:
            st.subheader("По дням")
            df = pd.read_sql("""
                SELECT DATE(created_at) as date, 
                       SUM(CASE WHEN predicted_label=1 THEN 1 ELSE 0 END) as positive,
                       SUM(CASE WHEN predicted_label=0 THEN 1 ELSE 0 END) as negative
                FROM predictions 
                WHERE created_at >= %s AND created_at < %s
                GROUP BY DATE(created_at) ORDER BY date
            """, conn, params=(start_date, end_date + timedelta(days=1)))
            
            if not df.empty:
                fig = px.bar(df, x='date', y=['positive', 'negative'], barmode='stack',
                            color_discrete_map={'positive': '#28a745', 'negative': '#dc3545'})
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Нет данных")
        
        st.markdown("---")
        st.subheader("Топ негативных отзывов")
        
        neg_df = pd.read_sql("""
            SELECT text, predicted_proba, created_at, source
            FROM predictions WHERE predicted_label = 0
            AND created_at >= %s AND created_at < %s
            ORDER BY predicted_proba LIMIT 10
        """, conn, params=(start_date, end_date + timedelta(days=1)))
        
        if not neg_df.empty:
            for _, row in neg_df.iterrows():
                with st.expander(f"{row['text'][:60]}... ({row['predicted_proba']:.1%})"):
                    st.write(row['text'])
                    st.caption(f"Источник: {row['source']} | {row['created_at']}")
        else:
            st.info("Нет негативных отзывов")
        
        conn.close()
        
    except Exception as e:
        st.error(f"Ошибка БД: {e}")
