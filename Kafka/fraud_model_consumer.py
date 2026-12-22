"""Consume fraud model version events and route failures to the DLQ."""

from datetime import datetime, timezone
import json
from kafka import KafkaConsumer, KafkaProducer
from schemas.kafka_config import KAFKA_BROKER, TOPICS


def create_consumer() -> KafkaConsumer:
    """Create a Kafka consumer with manual offset commits."""
    return KafkaConsumer(
        TOPICS["fraud_version"],
        bootstrap_servers=KAFKA_BROKER,
        group_id="fraud-model-consumer",
        enable_auto_commit=False,
        auto_offset_reset="earliest",
        value_deserializer=lambda x: json.loads(x.decode("utf-8")),
    )


def create_dlq_producer() -> KafkaProducer:
    """Create a Kafka producer for dead-letter queue (DLQ) messages."""
    return KafkaProducer(
        bootstrap_servers=KAFKA_BROKER,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )


def main() -> None:
    """Process incoming fraud model version messages with DLQ fallback."""
    consumer = create_consumer()
    dlq_producer = create_dlq_producer()

    print(f"Listening on topic '{TOPICS['fraud_version']}'...")

    try:
        for msg in consumer:
            try:
                data = msg.value
                # Validate required field before processing
                model_version = data["model_version"]
                print(f"Processing model version: {model_version}")

                # Process logic goes here

                consumer.commit()
            except Exception as exc:
                # Include error metadata so DLQ operators can diagnose failures
                dlq_payload = {
                    "original_message": msg.value,
                    "error": str(exc),
                    "topic": msg.topic,
                    "partition": msg.partition,
                    "offset": msg.offset,
                    "failed_at": datetime.now(timezone.utc).isoformat(),
                }
                print(f"Error processing message ({exc}) -> sending to DLQ")
                dlq_producer.send(TOPICS["dlq"], dlq_payload)
                # Flush DLQ write before committing offset to prevent data loss or infinite retries
                dlq_producer.flush()
                consumer.commit()
    except KeyboardInterrupt:
        print("Shutting down fraud model consumer...")
    finally:
        consumer.close()
        dlq_producer.close()


if __name__ == "__main__":
    main()

