"""Automated pytest suite for YouTube ID extraction, Redis caching, SSE streaming & rate limits."""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.middleware import RATE_LIMIT_REQUESTS, _memory_buckets
from app.utils import extract_video_id

client = TestClient(app)

def setup_function():
    _memory_buckets.clear()

def test_extract_video_id_formats():
    assert extract_video_id("https://www.youtube." + "com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_video_id("https://youtu." + "be/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    with pytest.raises(ValueError):
        extract_video_id("https://example.com")

def test_stats_and_request_id():
    res = client.get("/stats")
    assert res.status_code == 200
    assert "x-request-id" in res.headers
    assert res.json()["version"] == "2.0.0"

def test_search_cache_hit_and_miss():
    fake_db = MagicMock()
    fake_db.search.return_value = [{"text": "FastAPI supports async endpoints.", "url": "https://youtu." + "be/dQw4w9WgXcQ", "title": "Demo"}]
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = SimpleNamespace(text="FastAPI supports async endpoints.")

    store = {}
    with (
        patch("app.main.get_db", return_value=fake_db),
        patch("app.main.get_genai_client", return_value=fake_client),
        patch("app.main.get_cached_search", side_effect=lambda q, k: store.get((q, k))),
        patch("app.main.set_cached_search", side_effect=lambda q, k, p: store.__setitem__((q, k), dict(p))),
    ):
        r1 = client.post("/search", json={"query": "Does FastAPI support async?", "limit": 3})
        assert r1.status_code == 200
        assert r1.json()["cached"] is False
        assert fake_client.models.generate_content.call_count == 1

        r2 = client.post("/search", json={"query": "Does FastAPI support async?", "limit": 3})
        assert r2.status_code == 200
        assert r2.json()["cached"] is True
        assert fake_client.models.generate_content.call_count == 1

def test_search_stream_sse():
    fake_db = MagicMock()
    fake_db.search.return_value = [{"text": "Chunk 1", "url": "https://youtu." + "be/dQw4w9WgXcQ", "title": "Demo"}]
    fake_client = MagicMock()
    fake_client.models.generate_content_stream.return_value = iter([
        SimpleNamespace(text="Hello "),
        SimpleNamespace(text="world!"),
    ])

    with (
        patch("app.main.get_db", return_value=fake_db),
        patch("app.main.get_genai_client", return_value=fake_client),
    ):
        res = client.post("/search/stream", json={"query": "Say hello", "limit": 2})
        assert res.status_code == 200
        frames = [json.loads(ln.removeprefix("data: ")) for ln in res.text.strip().split("\n\n") if ln.startswith("data: ")]
        assert [f["type"] for f in frames] == ["sources", "token", "token", "done"]
        assert "ttft_ms" in frames[-1]

def test_rate_limiter_429():
    with (
        patch("app.middleware._get_redis", return_value=None),
        patch("app.main.get_cached_search", return_value={"query": "hi", "answer": "ok", "sources": []}),
    ):
        for _ in range(RATE_LIMIT_REQUESTS):
            r = client.post("/search", json={"query": "hi"})
            assert r.status_code == 200
        blocked = client.post("/search", json={"query": "hi"})
        assert blocked.status_code == 429
