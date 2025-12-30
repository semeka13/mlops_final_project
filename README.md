# Sentiment Analysis Service

Сервис для определения тональности отзывов. Классифицирует текст как позитивный или негативный.

## Зачем это нужно

Если у  вас интернет-магазин и каждый день приходит много отзывов, обрабатывать их все вручную нереально. Этот сервис делает это автоматически: загружаете отзыв, получаете ответ - позитивный он или негативный.

Можно использовать для:
- Фильтрации негативных отзывов (чтобы сразу реагировать)
- Мониторинга общего sentiment
- Аналитики по времени

## Как устроено

```
Streamlit UI --> FastAPI (ML) --> PostgreSQL
                     |
               RabbitMQ --> Consumer --> PostgreSQL
                     |
               Airflow (batch jobs)
                     |
               Grafana (мониторинг)
```

Основные компоненты:
- **FastAPI** - REST API для предсказаний
- **Streamlit** - веб-интерфейс
- **RabbitMQ** - очередь для асинхронной обработки
- **PostgreSQL** - хранение результатов
- **Airflow** - планировщик для batch-задач
- **Grafana** - дашборды

Модель - TF-IDF + Logistic Regression. Простая, но работает быстро и дает ~87% accuracy.

## Запуск

### Данные

Датасет: [Amazon Reviews](https://www.kaggle.com/datasets/yacharki/amazon-reviews-for-sa-binary-negative-positive-csv)

Скачать и положить в `data/train.csv`. Колонки:
- `class_index` - 1 для негатива, 2 для позитива
- `review_text` - текст отзыва

Если колонки другие - поменять в `config.yaml`.

### Обучение модели

```bash
docker build -f docker/Dockerfile.training -t sentiment-train .
docker run -v $(pwd)/data:/app/data -v $(pwd)/models:/app/models sentiment-train
```

Занимает минуты 3-5.

### Запуск всего

```bash
docker compose up -d
```

Подождать минуту-две пока все запустится.

## Где что

| Сервис | Адрес | Логин |
|--------|-------|-------|
| API docs | localhost:8000/docs | - |
| UI | localhost:8501 | - |
| Airflow | localhost:8080 | admin/admin |
| Grafana | localhost:3000 | admin/admin |
| RabbitMQ | localhost:15672 | guest/guest |

## API примеры

Предсказание:
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Great product!"}'
```

Health check:
```bash
curl http://localhost:8000/health
```

Перезагрузить модель:
```bash
curl -X POST http://localhost:8000/reload_model
```

## Структура

```
project/
├── app/
│   ├── common/          # общие штуки (конфиг, бд, логи)
│   ├── ml_service/      # FastAPI
│   ├── consumer/        # RabbitMQ consumer
│   └── ui/              # Streamlit
├── airflow/dags/        # DAG'и
├── docker/              # докерфайлы
├── scripts/             # train_model.py, init_db.py
├── data/                # данные
├── models/              # обученные модели
└── grafana/             # конфиги grafana
```

## Airflow

Два DAG'а:
1. `batch_inference_dag` - каждый день в 2:00, обрабатывает csv из data/raw/
2. `retrain_model_dag` - раз в неделю переобучает модель

## Остановка

```bash
docker compose down
```

Удалить все данные:
```bash
docker compose down -v
```
