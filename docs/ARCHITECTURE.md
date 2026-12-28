# Architecture

Requests flow **route → service → repository / worker**. Business rules and validation live in
services, never in routes.

```
HTTP ─▶ qalam/api/documents.py ─▶ services/document_service.py ─▶ repositories/{document,storage}_repository.py
                                        │
                                        └─▶ workers/ocr_worker.py (asyncio.Queue, one document at a time)
                                                 │ asyncio.to_thread
                                                 ▼
                                         services/ocr_service.py ─▶ services/vision/{openrouter,ollama}.py
                                         (PyMuPDF render, page thread pool)        (retry.py, rate_limiter)
```

| Module | Role |
|---|---|
| `qalam/main.py` | App factory. On startup (`lifespan`) it creates the storage tree, runs `alembic upgrade head` and starts the worker; on shutdown it drains the worker. Four exception handlers turn every error into `{"detail": {"code", "message"}}`. Also handles CORS (opt-in) and logs each request. |
| `qalam/api/` | Thin routes (`documents.py`) and dependency wiring (`deps.py`: session → repository → service). |
| `qalam/services/document_service.py` | Upload validation (content type, extension, `%PDF` magic, size cap), UUIDs, choosing the model for each upload, download readiness, Markdown edits, deletes. |
| `qalam/services/ocr_service.py` | The blocking pipeline and the single `PROMPT`. Pages are rendered on the calling thread (PyMuPDF isn't thread-safe) and transcribed concurrently, bounded by `MAX_CONCURRENT_REQUESTS`. |
| `qalam/services/vision/` | `VisionProvider` interface, OpenRouter and Ollama clients, shared retry (exponential backoff + jitter, honours `Retry-After`, retries 429/5xx/timeouts). |
| `qalam/services/sources.py` | Maps file types to how they become Markdown (PDF/image → VLM, text → local conversion). |
| `qalam/services/metrics.py` | Thread-safe per-run counters (requests, retries, cost, ETA) for logs and the CLI dashboard. |
| `qalam/core/rate_limiter.py` | Token bucket for cloud providers only. |
| `qalam/workers/ocr_worker.py` | A single serial consumer. It re-enqueues `queued`/`processing` documents on boot, writes progress back through the event loop, and records failures without crashing. Deletes cancel a job between pages. |
| `qalam/repositories/` | The only SQL (`document_repository.py`) and the only filesystem access (`storage_repository.py`, which streams in 1 MB chunks). |
| `qalam/database/` | The `Document` model, the async SQLite engine and `init_db()`. Alembic owns the schema. |
| `cli.py` | Batch CLI over the same `OcrService`. |

## Storage

```
storage/
  pdf/{uuid}.pdf
  markdown/{uuid}.md
  app.db            # metadata + file paths only, never file bytes
```

## Document lifecycle

`queued` → `processing` → `completed` | `failed`. Progress is 0–100. On completion the worker
records `processing_time_seconds`, `cost` (cloud runs only), `provider`, `model` and `page_count`.
