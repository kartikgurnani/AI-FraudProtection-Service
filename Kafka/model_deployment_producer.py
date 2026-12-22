"""Produce model deployment events to the configured Kafka topic."""

import json
from kafka import KafkaProducer
from schemas.kafka_config import KAFKA_BROKER, TOPICS


def create_producer() -> KafkaProducer:
    """Create an idempotent Kafka producer with JSON serialization."""
    return KafkaProducer(
        bootstrap_servers=KAFKA_BROKER,
        acks="all",
        enable_idempotence=True,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )


def main() -> None:
    """Publish a model deployment event and close the producer cleanly."""
    producer = create_producer()
    deployment_event = {
        "model_name": "fraud_detector",
        "version": "v3",
        "accuracy": 0.98,
        "deployed_at": "2026-02-26",
        "environment": "production",
    }

    try:
        producer.send(TOPICS["deployment"], deployment_event)
        producer.flush()
        print("Model deployment event sent")
    finally:
        producer.close()


if __name__ == "__main__":
    main()

