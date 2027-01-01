# Development

## Setup

```bash
python3 -m venv .venv
./.venv/bin/pip install -r requirements-dev.txt
```

Use `./.venv/bin/python -m <tool>` (uvicorn, pytest, alembic).

## Tests

```bash
./.venv/bin/python -m pytest
```

The suite runs fully offline. `tests/conftest.py` points storage and the DB at a temp directory
(env vars set before `qalam` is imported), ignores any `.env`, and swaps the real OCR for
`StubOcrService`. The worker, storage, repository, API and migrations all run for real. Tests that
touch the vision layer fake all HTTP (nothing is sent to OpenRouter, Ollama, LM Studio or a Hugging Face server), and
`conftest.py` clears `QALAM_LOCAL`, `QALAM_LOCAL_SERVER`, `QALAM_LOCAL_URL` and `QALAM_LOCAL_MODEL`
from the environment so a shell that exports them cannot change the results.
`tests/test_end_to_end.py` covers a full upload → OCR → download → edit → delete cycle, and checks
that the migrations match the models.

## Migrations

```bash
./.venv/bin/python -m alembic revision --autogenerate -m "describe change"   # after editing models.py
./.venv/bin/python -m alembic heads    # must print exactly one head
./.venv/bin/python -m alembic upgrade head
```

The app runs `upgrade head` at startup, so a second head stops it from booting.

## Tuning OCR quality

The `PROMPT` constant in `qalam/services/ocr_service.py` is the main lever, and
`tests/test_ocr_prompt_rules.py` pins its rules. Per-provider decoding settings live in
`services/vision/ollama.py` (`_MODEL_OPTIONS`), `services/vision/openrouter.py` and
`services/vision/lmstudio.py` and `services/vision/huggingface.py` (the last two share
`services/vision/local_chat.py`); response decoding for all but Ollama is shared in
`services/vision/chat_completions.py`. Raise `QALAM_DPI`
for small print or dense diacritics.

## Exporting the OpenAPI spec

```bash
./.venv/bin/python scripts/export_openapi.py     # rewrites docs/openapi.json
```

`tests/test_openapi_snapshot.py` fails when the schema changes. Regenerate only for a deliberate,
backward-compatible change, and update the client in `client/` in the same change.
