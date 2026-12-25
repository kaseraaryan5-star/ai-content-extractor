"""Optional Upstash Redis query cache with auto-invalidation for AI Content Extractor."""
import hashlib
import json
import os

CACHE_TTL_SEC = 86400
INDEX_NS = "yt_extractor:v2:ans:"

def _get_redis():
    url = os.getenv("UPSTASH_REDIS_REST_URL", "").strip()
    token = os.getenv("UPSTASH_REDIS_REST_TOKEN", "").strip()
    if not url or not token:
        return None
    try:
        from upstash_redis import Redis
        return Redis(url=url, token=token)
    except Exception:
        return None

def _make_key(query: str, limit: int) -> str:
    norm = f"{' '.join(query.lower().split())}|k={limit}"
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
    return f"{INDEX_NS}{digest}"

def get_cached_search(query: str, limit: int = 3):
    client = _get_redis()
    if not client:
        return None
    try:
        raw = client.get(_make_key(query, limit))
        if not raw:
            return None
        return json.loads(raw) if isinstance(raw, str) else raw
    except Exception:
        return None

def set_cached_search(query: str, limit: int, payload: dict) -> bool:
    client = _get_redis()
    if not client:
        return False
    try:
        client.set(_make_key(query, limit), json.dumps(payload), ex=CACHE_TTL_SEC)
        return True
    except Exception:
        return False

def clear_search_cache() -> int:
    client = _get_redis()
    if not client:
        return 0
    try:
        keys = client.keys(f"{INDEX_NS}*")
        if keys:
            client.delete(*keys)
            return len(keys)
    except Exception:
        pass
    return 0
