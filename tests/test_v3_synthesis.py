from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_v3_compare_videos_consensus_and_unique():
    payload = {
        "videos": [
            {
                "video_id": "v1",
                "title": "RAG Deep Dive",
                "segments": [
                    {"timestamp": "00:30", "text": "Qdrant vector search with Redis caching lowers latency."}
                ],
            },
            {
                "video_id": "v2",
                "title": "Agent Systems",
                "segments": [
                    {"timestamp": "01:45", "text": "Redis caching and LangGraph guardrails secure production agents."}
                ],
            },
        ],
        "top_k": 5,
    }
    res = client.post("/v3/compare-videos", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["video_count"] == 2
    consensus_terms = {t["term"] for t in data["consensus_topics"]}
    assert "redis" in consensus_terms
    assert "caching" in consensus_terms

def test_v3_structured_study_guide():
    payload = {
        "title": "FastAPI Streaming Guide",
        "segments": [
            {"timestamp": "00:15", "text": "Use async FastAPI endpoints with SSE token streaming."},
            {"timestamp": "02:00", "text": "Track TTFT latency and enforce per-IP rate limits."},
        ],
        "max_items": 4,
    }
    res = client.post("/v3/study-guide", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["title"] == "FastAPI Streaming Guide"
    assert data["segment_count"] == 2
    assert len(data["timestamped_takeaways"]) == 2
    assert len(data["revision_checklist"]) >= 1
