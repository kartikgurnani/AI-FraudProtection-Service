"""Produce build metadata events to the configured Kafka topic."""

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
    """Publish a build metadata event and close the producer cleanly."""
    producer = create_producer()
    event = {
        "build_version": "1.0.0",
        "build_date": "2024-04-27",
        "commit_hash": "abcdef123",
        "environment": "production",
        "project": "AI-FraudProtection-Service",
        "platform": "Windows",
    }

    try:
        producer.send(TOPICS["build"], event)
        producer.flush()
        print("Build event sent")
    finally:
        producer.close()


if __name__ == "__main__":
    main()

