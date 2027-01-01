# Architecture

Requests flow **route → service → repository / worker**. Business rules and validation live in
services, never in routes.

```
HTTP ─▶ qalam/api/documents.py ─▶ services/document_service.py ─▶ repositories/{document,storage}_repository.py
                                        │
                                        └─▶ workers/ocr_worker.py (asyncio.Queue, one document at a time)
                                                 │ asyncio.to_thread
                                                 ▼
                                         services/ocr_service.py ─▶ services/vision/{openrouter,ollama,lmstudio,huggingface}.py
                                         (PyMuPDF render, page thread pool)        (target.py, retry.py, rate_limiter)
```

| Module | Role |
|---|---|
| `qalam/main.py` | App factory. On startup (`lifespan`) it creates the storage tree, runs `alembic upgrade head` and starts the worker; on shutdown it drains the worker. Four exception handlers turn every error into `{"detail": {"code", "message"}}`. Also handles CORS (opt-in) and logs each request. |
| `qalam/api/` | Thin routes (`documents.py`) and dependency wiring (`deps.py`: session → repository → service). |
| `qalam/services/document_service.py` | Upload validation (content type, extension, `%PDF` magic, size cap), UUIDs, choosing the model for each upload, download readiness, Markdown edits, deletes. |
| `qalam/services/ocr_service.py` | The blocking pipeline and the single `PROMPT`. Pages are rendered on the calling thread (PyMuPDF isn't thread-safe) and transcribed concurrently, bounded by `MAX_CONCURRENT_REQUESTS`. |
| `qalam/services/vision/` | `VisionProvider` interface and the OpenRouter, Ollama, LM Studio and Hugging Face (TGI or vLLM) clients. `target.py` resolves the settings into a `VisionTarget` (mode, provider, address, model). `chat_completions.py` holds the request and response handling shared by OpenRouter, LM Studio and Hugging Face. `local_chat.py` is the base class of the two OpenAI-compatible local providers (page requests, retries, model caching). `lmstudio.py` also finds the loaded vision model; `huggingface.py` asks `GET /v1/models` for the one served model. Shared retry in `retry.py` (exponential backoff + jitter, honours `Retry-After`, retries 429/5xx/timeouts). |
| `qalam/services/sources.py` | Maps file types to how they become Markdown (PDF/image → VLM, text → local conversion). |
| `qalam/services/metrics.py` | Thread-safe per-run counters (requests, retries, cost, ETA) for logs and the CLI dashboard. |
| `qalam/core/rate_limiter.py` | Token bucket for cloud providers only. |
| `qalam/workers/ocr_worker.py` | A single serial consumer. It re-enqueues `queued`/`processing` documents on boot, writes progress back through the event loop, and records failures without crashing. Deletes cancel a job between pages. |
| `qalam/repositories/` | The only SQL (`document_repository.py`) and the only filesystem access (`storage_repository.py`, which streams in 1 MB chunks). |
| `qalam/database/` | The `Document` model, the async SQLite engine and `init_db()`. Alembic owns the schema. |
| `cli.py` | Batch CLI over the same `OcrService`. |

## Choosing the vision backend

`resolve_vision_target` (pure, no network) decides in this order: command line, then an explicit
`QALAM_LOCAL`, then `VISION_PROVIDER`, then `openrouter`.

| `QALAM_LOCAL` | `VISION_PROVIDER` | Mode | Provider |
|---|---|---|---|
| `on` | any | local | `QALAM_LOCAL_SERVER` (default `ollama`) |
| `off` | any, including `ollama` | API | `openrouter` |
| not set | `ollama` | local | `ollama` (`QALAM_LOCAL_SERVER` is ignored, with a warning) |
| not set | `openrouter` or not set | API | `openrouter` |

`OcrService.ensure_ready` is the preflight. It resolves the target, builds the provider (the API key
is checked there), and runs the provider's `check_ready` (for a local server, one cheap request; for
LM Studio and Hugging Face it also finds the model to use). Failures are `VisionUnavailableError` subclasses
(HTTP 503) that name the `.env` variable to fix, and nothing falls back to the other mode. It runs:

- at startup, in every mode, only to log the result (the app still starts when it fails);
- on each upload, only when `QALAM_LOCAL` is set, before anything is stored (503);
- in the CLI, always, before the first page (exit code 1);
- before the first page of a run that has not been checked yet (the document then fails with the message).

Setups that do not set `QALAM_LOCAL` keep the older behaviour: the upload is accepted and the document
turns `failed` later with the same message. The `provider` stored on a document is the effective
backend: `openrouter`, `ollama`, `lmstudio` or `huggingface`.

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
