# CLAUDE.md

Qalam OCR: a standalone, end-to-end Arabic OCR service (PDF → page images → vision-language model →
Markdown). It has a FastAPI REST API (`qalam/`) and a CLI (`cli.py`) that share one `OcrService`, plus
a Python client SDK (`client/`, package `qalam_client`) for other projects that call the service.
There's no auth, by design. See `README.md` and `docs/ARCHITECTURE.md`.

## Commands

- Install: `python3 -m venv .venv && ./.venv/bin/pip install -r requirements-dev.txt`
- Run the API: `./.venv/bin/python -m uvicorn qalam.main:app --reload` (port 8000)
- Run the CLI: `./.venv/bin/python cli.py <pdf|image|folder>`
- Tests (offline, must pass before calling work done): `./.venv/bin/python -m pytest` (server and
  client contract) and `cd client && ../.venv/bin/python -m pytest` (client)
- Migrations: `./.venv/bin/python -m alembic revision --autogenerate -m "..."`, then make sure
  `alembic heads` shows exactly one head.

## Rules

- Other projects depend on the API. `docs/openapi.json` is its contract, and
  `tests/test_openapi_snapshot.py` fails when the schema changes. Regenerate it with
  `scripts/export_openapi.py` only for a deliberate, backward-compatible change, and update the
  client in `client/` (with its tests) in the same change. Keep the client depending on `httpx` only,
  and its `__version__` equal to `app_version`.

- Layering is route → service → repository/worker. Keep routes thin and put validation in services.
  Only `document_repository.py` issues SQL, and only `storage_repository.py` touches `storage/`.
- The DB stores file paths, never file bytes.
- Every error goes out as `{"detail": {"code", "message"}}`. Add new domain errors as `AppError`
  subclasses in `qalam/core/exceptions.py`.
- Settings live in `qalam/core/config.py` (prefix `QALAM_`, plus bare aliases such as
  `VISION_PROVIDER` and `OPENROUTER_API_KEY`). Never read or write real `.env` files.
- The Arabic `PROMPT` in `qalam/services/ocr_service.py` is the main quality lever. Don't rewrite
  it, or any other Arabic string, without asking, and keep `tests/test_ocr_prompt_rules.py` green.
- Use `logging` through `qalam.core.logging.get_logger`, never `print()`, in `qalam/`.
- For a bug fix, write the failing test first. Never weaken a test to get green.
