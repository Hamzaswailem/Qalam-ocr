# API

Base path: `/api/v1`. There is no authentication. OpenAPI is served at `/docs`, `/redoc` and
`/openapi.json`, and the committed copy is [openapi.json](openapi.json). For the Python client and
how to add Qalam to another project, see [INTEGRATION.md](INTEGRATION.md).

Every error uses one envelope:

```json
{"detail": {"code": "DOCUMENT_NOT_FOUND", "message": "Document does not exist."}}
```

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Liveness: `{"status": "ok"}` |
| POST | `/api/v1/documents` | Upload a PDF (multipart `file`, optional `model`). Returns 201 with `id`, `status: queued`, `provider`, `model` |
| GET | `/api/v1/documents` | Paginated list, newest first. Query: `limit` (1–200, default 50), `offset`, `status` |
| GET | `/api/v1/documents/{id}` | Status. `queued`/`processing` → `progress`; `completed` → `links`; `failed` → `error` |
| GET | `/api/v1/documents/{id}/pdf` | Stream the original PDF |
| GET | `/api/v1/documents/{id}/markdown` | Stream the Markdown (409 `RESULT_NOT_READY` until completed) |
| PUT | `/api/v1/documents/{id}/markdown` | Replace the Markdown: body `{"content": "..."}` (409 unless completed) |
| DELETE | `/api/v1/documents/{id}` | Delete the row and both files; cancels a running OCR job |

## Error codes

| Code | Status | When |
|---|---|---|
| `UNSUPPORTED_FILE_TYPE` | 400 | Not a PDF (content type, extension, or `%PDF` magic bytes) |
| `FILE_TOO_LARGE` | 400 | Over `QALAM_MAX_UPLOAD_BYTES` (200 MB default) |
| `DOCUMENT_NOT_FOUND` | 404 | Unknown id, or the source file is gone |
| `RESULT_NOT_READY` | 409 | Markdown requested or edited before OCR completed |
| `VALIDATION_ERROR` | 422 | Bad query/body parameters |
| `STORAGE_ERROR` | 500 | A file could not be written |
| `INTERNAL_ERROR` | 500 | Anything unexpected |

## Markdown format

Pages are joined with `\n\n---\n\n` and each is tagged `<!-- page N -->`. A page that fails after all
retries becomes `<!-- page N — OCR FAILED: ... -->`. The job is `failed` only if every non-blank page
fails.
