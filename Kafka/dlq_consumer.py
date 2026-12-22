"""Consume and inspect failed messages from the Kafka dead-letter queue (DLQ)."""

import json
from kafka import KafkaConsumer
from schemas.kafka_config import KAFKA_BROKER, TOPICS


def create_consumer() -> KafkaConsumer:
    """Create a Kafka consumer subscribed to the DLQ topic."""
    return KafkaConsumer(
        TOPICS["dlq"],
        bootstrap_servers=KAFKA_BROKER,
        group_id="dlq-consumer",
        auto_offset_reset="earliest",
        value_deserializer=lambda x: json.loads(x.decode("utf-8")),
    )


def main() -> None:
    """Continuously read and log messages routed to the DLQ."""
    consumer = create_consumer()
    print(f"Listening on DLQ topic '{TOPICS['dlq']}'...")

    try:
        for msg in consumer:
            print("Failed message:", msg.value)
    except KeyboardInterrupt:
        print("Shutting down DLQ consumer...")
    finally:
        consumer.close()


if __name__ == "__main__":
    main()

