"""Environment-backed configuration for build metadata Kafka scripts."""

import os

# Broker endpoint and default topic (override via environment variables in production)
KAFKA_BROKER = os.getenv("KAFKA_BROKER", "localhost:9092")
TOPIC_NAME = os.getenv("KAFKA_BUILD_TOPIC", "build_metadata")

# Service identification metadata
SERVICE_NAME = os.getenv("SERVICE_NAME", "AI-FraudProtection-Service")
ENVIRONMENT = os.getenv("ENVIRONMENT", "production")

