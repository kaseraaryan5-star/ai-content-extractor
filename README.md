# AI Content Extractor: YouTube Video Q&A

Ask grounded questions about any public YouTube video — with a **Streamlit Gemini Vision UI**, an **async FastAPI Whisper + Qdrant RAG service**, **SSE streaming**, **Upstash Redis caching**, and **multi-video cross-source synthesis**.

**Live demo:** https://aryan-yt-analyzer-2026.streamlit.app  
_Free-tier hosting may take a few seconds to wake up on first load._

[demo.gif]

## Two Modes

| Mode | What It Does | Stack |
| :--- | :--- | :--- |
| **Streamlit Demo** (`app/ui.py`, `app/vision_utils.py`) | Gemini watches and listens to 10-minute video segments in parallel, caches a timestamped description on disk, and streams answers | Python, Streamlit, Google Gemini |
| **FastAPI RAG Service** (`app/main.py`, `app/pipeline.py`, `app/vector_db.py`) | Downloads audio, transcribes with Whisper, indexes chunks in Qdrant, and answers queries with SSE streaming + optional Redis caching | FastAPI, `yt-dlp`, Whisper, Sentence-Transformers, Qdrant, Upstash Redis |

## Architecture

### 1. Streamlit Mode (Gemini Multimodal Video Analysis)

```mermaid
flowchart LR
  U[YouTube URL] --> S[Split into 10-min chunks<br/>up to 4 in parallel]
  S --> G[Gemini timestamped description<br/>visual + spoken]
  G --> C[(Disk cache)]
  Q[Question] --> A[Gemini streamed answer<br/>in English]
  C --> A
```

- Retries automatically on `503`/`429` errors with fallback to a secondary Gemini model.
- Caches descriptions per video on disk so follow-up questions skip re-analysis.
- Always answers in English even for Hindi videos.

### 2. FastAPI Service (Whisper + Qdrant RAG)

```mermaid
flowchart LR
  U[YouTube URL] --> D[yt-dlp audio] --> W[Whisper transcript<br/>NumPy array] --> CH[500-char chunks<br/>50 overlap] --> QDR[(Qdrant<br/>384-dim cosine)]
  Q[Question] --> RC{Upstash Redis<br/>24h TTL?}
  RC -- Hit --> OUT[Cached Answer]
  RC -- Miss --> E[Embed + Top-3 Search] --> GM[Gemini / SSE Stream] --> OUT
  QDR --> E
```

- Uses `paraphrase-multilingual-MiniLM-L12-v2` (384-dim, cosine distance) and LangChain `RecursiveCharacterTextSplitter` (500 chars, 50 overlap).
- Fails open gracefully when `UPSTASH_REDIS_REST_URL` / `UPSTASH_REDIS_REST_TOKEN` are not configured.

## Key Features (v2 & v3)

- **Async FastAPI Backend (`app/main.py`):** Non-blocking `/process-video`, `/search`, `/search/stream`, `/stats`, `/v3/compare-videos`, and `/v3/study-guide` routes with lazy model loading.
- **SSE Token Streaming (`POST /search/stream`):** Emits retrieved Qdrant transcript chunks first, followed by live Gemini tokens and `ttft_ms` latency metrics.
- **Upstash Redis Cache (`app/cache.py`):** Normalized SHA-256 `(query, limit)` query caching (`yt_extractor:v2:ans:*`, 24h TTL) with automatic invalidation when a new video is processed.
- **Rate Limiting & Observability (`app/middleware.py`):** Sliding-window per-IP `429` protection and structured JSON request logs (`X-Request-ID`).
- **Multi-Video Cross-Source Synthesis (`POST /v3/compare-videos`, `app/multi_video_synthesis.py`):** Compares transcripts across multiple videos to extract shared consensus concepts, coverage percentages, and unique timestamped citations per video.
- **Timestamped Study-Guide Generator (`POST /v3/study-guide`):** Converts raw transcript segments into ranked key concepts, timestamped takeaways, and revision checklists.

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Health check |
| `GET` | `/stats` | Runtime telemetry |
| `POST` | `/process-video` | Download, transcribe, chunk, embed, and store a YouTube video |
| `POST` | `/search` | Retrieve top-3 chunks and generate an answer with sources |
| `POST` | `/search/stream` | Stream retrieved chunks + live Gemini tokens over SSE (`ttft_ms`) |
| `POST` | `/v3/compare-videos` | Multi-video consensus & timestamped cross-source comparison |
| `POST` | `/v3/study-guide` | Generate structured study guide & revision checklist |

## Setup

```bash
git clone [https://github.com/kaseraaryan5-star/ai-content-extractor.git](https://github.com/kaseraaryan5-star/ai-content-extractor.git)
cd ai-content-extractor
pip install -r requirements.txt
```

Create `.env`:

```env
GOOGLE_API_KEY=your_key_here
# Optional: enable 24h Upstash Redis query caching
UPSTASH_REDIS_REST_URL=
UPSTASH_REDIS_REST_TOKEN=
```

Run **Streamlit UI**:

```bash
streamlit run app/ui.py
```

Run **FastAPI service**:

```bash
uvicorn app.main:app --reload
```

Or with **Docker Compose**:

```bash
docker compose up --build
```

## Testing

```bash
python -m pytest -q
# 7 passed in 0.23s
```

Covers URL parsing, caching logic, SSE framing, rate limiting (`tests/test_api_and_utils.py`), multi-video consensus synthesis, and study-guide generation (`tests/test_v3_synthesis.py`).

## Known Limitations

- First-time analysis of a long video in the Streamlit demo is slow because Gemini processes the full video in parallel chunks.
- The public live demo shares a single API key, so heavy traffic can trigger rate limits.
- RAG search answers do not yet attach exact source timestamps on every retrieved chunk.
- Planned: add measured cold-query vs. Redis cache-hit latency/TTFT telemetry and a small retrieval eval set on chunk sizes.

## Project Layout

```text
app/
  ui.py                     Streamlit interface (live demo)
  vision_utils.py           Gemini parallel video analysis, disk cache, retries
  main.py                   Async FastAPI endpoints (v1/v2/v3)
  pipeline.py               yt-dlp + Whisper + chunking
  vector_db.py              Qdrant storage and cosine similarity search
  cache.py                  Optional Upstash Redis 24h TTL query cache
  middleware.py             Sliding-window rate limiting & structured JSON logs
  multi_video_synthesis.py  Multi-video comparison & study-guide engine
tests/
  test_api_and_utils.py     API, URL, cache, SSE & rate-limit tests
  test_v3_synthesis.py      Cross-video synthesis & study-guide tests
Dockerfile / docker-compose.yml
```

## Author

**Aryan Kasera** · [GitHub](https://github.com/kaseraaryan5-star) · [LinkedIn](https://linkedin.com/in/aryan-kasera-ai) · [Portfolio](https://aryan-kasera-ai.netlify.app)