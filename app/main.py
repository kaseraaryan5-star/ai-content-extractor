"""Async FastAPI v2.0.0: Multimodal YouTube RAG with SSE Streaming, Redis Cache & Rate Limiting."""
import asyncio
import json
import os
import sys
import time

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

load_dotenv()
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.cache import _get_redis, clear_search_cache, get_cached_search, set_cached_search
from app.middleware import (
    RATE_LIMIT_REQUESTS,
    RATE_LIMIT_WINDOW_SEC,
    ObservabilityAndRateLimitMiddleware,
)

app = FastAPI(
    title="AI Content Extractor API",
    description="Multilingual YouTube Video RAG Backend with Qdrant, Gemini, SSE Streaming & Upstash Redis Cache",
    version="3.0.0",
)

app.add_middleware(ObservabilityAndRateLimitMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_pipeline = None
_db = None
_client = None

def get_pipeline():
    global _pipeline
    if _pipeline is None:
        from app.pipeline import ProcessingPipeline
        _pipeline = ProcessingPipeline()
    return _pipeline

def get_db():
    global _db
    if _db is None:
        from app.vector_db import VectorStore
        _db = VectorStore()
    return _db

def get_genai_client():
    global _client
    if _client is None:
        from google import genai
        _client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
    return _client

class VideoRequest(BaseModel):
    url: str = Field(..., min_length=10)

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    limit: int = Field(default=3, ge=1, le=15)

def _build_prompt(context_text: str, query_text: str) -> str:
    return (
        "You are a strict fact-extraction AI assistant. Answer the user's question using ONLY "
        "the exact facts presented in the Context. Do NOT assume, guess, or bring in outside "
        "general knowledge. If the answer is not in the context, state that it is not present.\n\n"
        f"Context:\n{context_text}\n\nQuestion: {query_text}\n\nAnswer:"
    )

@app.get("/")
async def read_root():
    return {
        "status": "ok",
        "service": "ai-content-extractor",
        "version": "2.0.0",
        "features": ["youtube-transcript-rag", "multilingual-qdrant", "sse-stream", "redis-cache", "rate-limit"],
    }

@app.get("/health")
async def health():
    return {"status": "healthy"}

@app.get("/stats")
async def stats():
    redis_ok = await asyncio.to_thread(lambda: _get_redis() is not None)
    return {
        "service": "ai-content-extractor",
        "version": "2.0.0",
        "redis_cache_enabled": redis_ok,
        "rate_limit": {"max_requests": RATE_LIMIT_REQUESTS, "window_seconds": RATE_LIMIT_WINDOW_SEC},
    }

@app.post("/process-video")
async def process_video(request: VideoRequest):
    start = time.perf_counter()
    try:
        transcript = await asyncio.to_thread(lambda: get_pipeline().process_video(request.url))
        cleared = await asyncio.to_thread(clear_search_cache)
        return {
            "status": "success",
            "message": "Video processed and stored successfully",
            "transcript_chars": len(transcript),
            "cache_keys_cleared": cleared,
            "latency_ms": round((time.perf_counter() - start) * 1000, 2),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/search")
async def search(request: SearchRequest):
    query_text = request.query.strip()
    if not query_text:
        raise HTTPException(status_code=400, detail="query is empty")

    start = time.perf_counter()
    cached = await asyncio.to_thread(get_cached_search, query_text, request.limit)
    if cached:
        cached["cached"] = True
        cached["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
        return cached

    results = await asyncio.to_thread(lambda: get_db().search(query_text, limit=request.limit))
    context_text = "\n".join([
        res.get("text", "") if isinstance(res, dict) else str(res) for res in results
    ])
    prompt = _build_prompt(context_text, query_text)

    def _call_llm():
        resp = get_genai_client().models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            contents=prompt,
        )
        return resp.text or ""

    try:
        answer = await asyncio.to_thread(_call_llm)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"LLM generation failed: {e}")

    payload = {"query": query_text, "answer": answer, "sources": results}
    await asyncio.to_thread(set_cached_search, query_text, request.limit, payload)
    payload["cached"] = False
    payload["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
    return payload

@app.post("/search/stream")
async def search_stream(request: SearchRequest):
    query_text = request.query.strip()
    if not query_text:
        raise HTTPException(status_code=400, detail="query is empty")

    async def event_generator():
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def worker():
            t0 = time.perf_counter()
            ttft_ms = None
            try:
                results = get_db().search(query_text, limit=request.limit)
                loop.call_soon_threadsafe(queue.put_nowait, {"type": "sources", "sources": results})

                context_text = "\n".join([
                    res.get("text", "") if isinstance(res, dict) else str(res) for res in results
                ])
                prompt = _build_prompt(context_text, query_text)

                for chunk in get_genai_client().models.generate_content_stream(
                    model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
                    contents=prompt,
                ):
                    if chunk.text:
                        if ttft_ms is None:
                            ttft_ms = round((time.perf_counter() - t0) * 1000, 2)
                        loop.call_soon_threadsafe(queue.put_nowait, {"type": "token", "text": chunk.text})

                total_ms = round((time.perf_counter() - t0) * 1000, 2)
                loop.call_soon_threadsafe(queue.put_nowait, {
                    "type": "done",
                    "ttft_ms": ttft_ms if ttft_ms is not None else total_ms,
                    "total_ms": total_ms,
                })
            except Exception as e:
                loop.call_soon_threadsafe(queue.put_nowait, {"type": "error", "detail": str(e)})
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        loop.run_in_executor(None, worker)
        while True:
            item = await queue.get()
            if item is None:
                break
            yield f"data: {json.dumps(item)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# --- v3.0.0: Multi-Video Cross-Source Synthesis & Structured Study-Guide Endpoints ---
from typing import Any, Dict, List
from pydantic import BaseModel, Field
from app.multi_video_synthesis import build_structured_study_guide, compare_video_transcripts

class TranscriptSegment(BaseModel):
    timestamp: str = "00:00"
    text: str

class VideoTranscriptInput(BaseModel):
    video_id: str
    title: str
    segments: List[TranscriptSegment] = Field(default_factory=list)

class CompareVideosRequest(BaseModel):
    videos: List[VideoTranscriptInput] = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)

class StudyGuideRequest(BaseModel):
    title: str
    segments: List[TranscriptSegment] = Field(..., min_length=1)
    max_items: int = Field(default=5, ge=1, le=15)

@app.post("/v3/compare-videos")
async def v3_compare_videos(req: CompareVideosRequest):
    return compare_video_transcripts([v.model_dump() for v in req.videos], top_k=req.top_k)

@app.post("/v3/study-guide")
async def v3_study_guide(req: StudyGuideRequest):
    return build_structured_study_guide(
        title=req.title,
        segments=[s.model_dump() for s in req.segments],
        max_items=req.max_items,
    )
