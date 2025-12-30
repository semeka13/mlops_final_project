import json
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pika
import requests
from pika.exceptions import AMQPConnectionError

from app.common.config import Config
from app.common.db import insert_prediction
from app.common.logging_config import get_logger

logger = get_logger("consumer")
config = Config()


class Consumer:
    def __init__(self):
        self.connection = None
        self.channel = None
        self.queue = config.rabbitmq_queue_input
        self.ml_url = config.ml_service_url
    
    def connect(self, retries=30, delay=5):
        logger.info(f"connecting to rabbitmq {config.rabbitmq_host}")
        
        creds = pika.PlainCredentials(config.rabbitmq_user, config.rabbitmq_password)
        params = pika.ConnectionParameters(
            host=config.rabbitmq_host,
            port=config.rabbitmq_port,
            credentials=creds,
            heartbeat=600,
        )
        
        for i in range(retries):
            try:
                self.connection = pika.BlockingConnection(params)
                self.channel = self.connection.channel()
                self.channel.queue_declare(queue=self.queue, durable=True)
                self.channel.basic_qos(prefetch_count=1)
                logger.info("connected")
                return True
            except AMQPConnectionError:
                logger.warning(f"not ready, retry {i+1}/{retries}")
                time.sleep(delay)
        
        return False
    
    def wait_for_ml_service(self, retries=30, delay=5):
        logger.info(f"waiting for ml service {self.ml_url}")
        
        for i in range(retries):
            try:
                r = requests.get(f"{self.ml_url}/health", timeout=5)
                if r.status_code == 200 and r.json().get('model_loaded'):
                    logger.info("ml service ready")
                    return True
            except:
                pass
            logger.warning(f"ml not ready, retry {i+1}/{retries}")
            time.sleep(delay)
        
        return False
    
    def process_message(self, ch, method, props, body):
        try:
            msg = json.loads(body.decode())
            text = msg.get('text', '')
            
            if not text:
                ch.basic_ack(delivery_tag=method.delivery_tag)
                return
            
            logger.info(f"processing: {text[:50]}...")
            
            r = requests.post(
                f"{self.ml_url}/predict",
                json={"text": text, "save_to_db": False},
                timeout=30
            )
            r.raise_for_status()
            pred = r.json()['predictions'][0]
            
            logger.info(f"result: {pred['label_name']} ({pred['probability']:.2%})")
            
            try:
                insert_prediction(text, pred['label'], pred['probability'], 'broker')
            except Exception as e:
                logger.error(f"db error: {e}")
            
            ch.basic_ack(delivery_tag=method.delivery_tag)
            
        except json.JSONDecodeError:
            logger.error("invalid json")
            ch.basic_nack(delivery_tag=method.delivery_tag, requeue=False)
        except requests.RequestException as e:
            logger.error(f"ml service error: {e}")
            ch.basic_nack(delivery_tag=method.delivery_tag, requeue=True)
            time.sleep(1)
        except Exception as e:
            logger.error(f"error: {e}")
            ch.basic_nack(delivery_tag=method.delivery_tag, requeue=False)
    
    def run(self):
        logger.info(f"starting on queue {self.queue}")
        self.channel.basic_consume(queue=self.queue, on_message_callback=self.process_message)
        
        try:
            self.channel.start_consuming()
        except KeyboardInterrupt:
            self.channel.stop_consuming()
        
        if self.connection:
            self.connection.close()


def main():
    logger.info("consumer starting")
    
    consumer = Consumer()
    
    if not consumer.connect():
        logger.error("failed to connect to rabbitmq")
        sys.exit(1)
    
    if not consumer.wait_for_ml_service():
        logger.error("ml service not available")
        sys.exit(1)
    
    consumer.run()


if __name__ == "__main__":
    main()
