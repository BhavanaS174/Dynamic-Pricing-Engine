"""Optional Redis cache for last recommendation per SKU."""

from __future__ import annotations

from typing import Any

from api.config import settings


def get_redis():
    if not settings.redis_url:
        return None
    try:
        import redis
    except ImportError:
        return None
    return redis.Redis.from_url(settings.redis_url, decode_responses=True)


def cache_get_json(key: str) -> dict[str, Any] | None:
    r = get_redis()
    if r is None:
        return None
    raw = r.get(key)
    if not raw:
        return None
    import json

    return json.loads(raw)


def cache_set_json(key: str, value: dict[str, Any], ttl_seconds: int = 300) -> None:
    r = get_redis()
    if r is None:
        return
    import json

    r.setex(key, ttl_seconds, json.dumps(value))
