# Qalam OCR

An end-to-end OCR service for Arabic books. Upload a PDF and Qalam renders each page to an image,
sends it to a vision-language model with a prompt tuned for Arabic (tashkeel kept, RTL reading order,
headings, tables and footnotes), and gives you back Markdown. A REST API and a command-line tool use
the same pipeline.

- **Providers:** OpenRouter (cloud, the default) or Ollama (local and fully offline).
- **Storage:** local only. SQLite holds metadata and file paths; PDFs and Markdown are files under `storage/`.
- **No authentication.** Run it on a private network or behind your own gateway. Docker Compose
  publishes it on `127.0.0.1` only.

## Quick start

### Docker

```bash
cp .env.example .env          # set OPENROUTER_API_KEY
docker compose up -d --build
curl http://127.0.0.1:8000/health
```

### Local venv

```bash
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
cp .env.example .env          # set OPENROUTER_API_KEY
./.venv/bin/python -m uvicorn qalam.main:app --reload
# Swagger UI: http://127.0.0.1:8000/docs
```

To run locally with no network, install [Ollama](https://ollama.com), run `ollama pull qwen2.5vl:7b`,
and set `VISION_PROVIDER=ollama`.

## Using the API

```bash
# 1. Upload. The response carries the document id; OCR starts in the background.
curl -F file=@mybook.pdf http://127.0.0.1:8000/api/v1/documents
#    Pick another model for this one document:
curl -F file=@mybook.pdf -F model=qwen/qwen3-vl-8b-instruct http://127.0.0.1:8000/api/v1/documents

# 2. Poll until status is "completed" (or "failed", with an error).
curl http://127.0.0.1:8000/api/v1/documents/<id>

# 3. Download the Markdown (or the original PDF).
curl -OJ http://127.0.0.1:8000/api/v1/documents/<id>/markdown

# 4. Optionally save a corrected version, or delete the document and its files.
curl -X PUT -H 'Content-Type: application/json' \
     -d '{"content":"# العنوان\n\nنص مصحح"}' http://127.0.0.1:8000/api/v1/documents/<id>/markdown
curl -X DELETE http://127.0.0.1:8000/api/v1/documents/<id>
```

Every route is listed in [docs/API.md](docs/API.md).

## Use it from another project

Run Qalam as a service next to your app, then call it from your code:

```yaml
# your docker-compose.yml
qalam:
  build: https://github.com/Hamzaswailem/Qalam-ocr.git#v0.1.0
  environment: { OPENROUTER_API_KEY: "${OPENROUTER_API_KEY}" }
  volumes: ["./qalam-storage:/app/storage"]
```

```bash
pip install "qalam-client @ git+https://github.com/Hamzaswailem/Qalam-ocr.git@v0.1.0#subdirectory=client"
```

```python
from qalam_client import QalamClient

with QalamClient("http://qalam:8000") as qalam:
    markdown = qalam.transcribe("book.pdf")
```

Other languages can use the REST API or generate a client from [docs/openapi.json](docs/openapi.json).
The full guide is in [docs/INTEGRATION.md](docs/INTEGRATION.md), and every client method is in
[client/README.md](client/README.md).

## Command line

```bash
./.venv/bin/python cli.py mybook.pdf                    # -> output/mybook.md
./.venv/bin/python cli.py mybook.pdf --pages 1-20       # page range
./.venv/bin/python cli.py scans/                        # every PDF/image in a folder
./.venv/bin/python cli.py mybook.pdf --dpi 400 --concurrency 5
./.venv/bin/python cli.py mybook.pdf --provider ollama --model qwen2.5vl:32b
```

When run in a terminal, the CLI shows a live dashboard with progress, requests per second, retries
and ETA.

## Configuration

All settings come from environment variables or `.env`; [.env.example](.env.example) lists them
with their defaults. The main ones are `VISION_PROVIDER`, `OPENROUTER_API_KEY`, `OPENROUTER_MODEL`,
`MAX_CONCURRENT_REQUESTS`, `REQUESTS_PER_MINUTE`, `QALAM_DPI` and `QALAM_LOG_LEVEL`.

## Development

```bash
./.venv/bin/pip install -r requirements-dev.txt
./.venv/bin/python -m pytest          # offline, no model calls
```

See [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
