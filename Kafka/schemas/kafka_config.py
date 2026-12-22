"""Shared Kafka broker configuration and topic name mappings."""

import os

# Allow overriding the broker address via environment variable (e.g., in Docker/K8s)
KAFKA_BROKER = os.getenv("KAFKA_BROKER", "localhost:9092")

# Canonical Kafka topic names used by producers and consumers
TOPICS = {
    "build": "build_metadata",
    "deployment": "model_deployment",
    "fraud_version": "fraud_model_versions",
    "dlq": "dead_letter_queue",
}

