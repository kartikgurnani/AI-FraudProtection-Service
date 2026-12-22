"""Streamlit dashboard for streaming build metadata events from Kafka."""

import json
import os
import streamlit as st
from kafka import KafkaConsumer
from kafka.errors import KafkaError

# Allow overriding broker and topic via environment variables
KAFKA_BROKER = os.getenv("KAFKA_BROKER", "localhost:9092")
BUILD_TOPIC = os.getenv("KAFKA_BUILD_TOPIC", "build_metadata")

st.title("🚀 Build Events Dashboard")

placeholder = st.empty()

try:
    consumer = KafkaConsumer(
        BUILD_TOPIC,
        bootstrap_servers=KAFKA_BROKER,
        auto_offset_reset="earliest",
        value_deserializer=lambda x: json.loads(x.decode("utf-8")),
    )
    try:
        for msg in consumer:
            placeholder.json(msg.value)
    finally:
        consumer.close()
except KafkaError as exc:
    st.error(f"Kafka connection error: {exc}")

