"""Optional Kafka publisher for price-update alerts."""

from __future__ import annotations

import json
from typing import Any

from api.config import settings


def publish_price_update(payload: dict[str, Any]) -> None:
    if not settings.kafka_bootstrap:
        return
    try:
        from kafka import KafkaProducer
    except ImportError:
        return

    producer = KafkaProducer(
        bootstrap_servers=settings.kafka_bootstrap,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )
    try:
        producer.send(settings.kafka_topic_price_updates, payload)
        producer.flush(timeout=2)
    finally:
        producer.close()
