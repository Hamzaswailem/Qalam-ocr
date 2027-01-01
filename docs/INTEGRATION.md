# Using Qalam OCR from another project

Qalam runs as its own service. Your project starts it next to your app, then talks to it over HTTP,
either with the Python client or with plain REST from any language.

## 1. Add the service

Paste this into your project's `docker-compose.yml`. Compose builds the image straight from GitHub,
so no registry is needed:

```yaml
services:
  qalam:
    build: https://github.com/Hamzaswailem/Qalam-ocr.git#v0.1.0
    environment:
      OPENROUTER_API_KEY: "${OPENROUTER_API_KEY}"
      # OPENROUTER_MODEL: qwen/qwen3-vl-235b-a22b-instruct
      # MAX_CONCURRENT_REQUESTS: "3"
    volumes:
      - ./qalam-storage:/app/storage      # PDFs, Markdown and the SQLite DB
    restart: unless-stopped

  your-app:
    # ...
    environment:
      QALAM_URL: http://qalam:8000
    depends_on: [qalam]
```

Your app reaches it at `http://qalam:8000` over the Compose network. **Don't publish its port.** Qalam
has no authentication, so anything that can reach it can upload, read and delete documents. Keep it on
the private network and put your own auth in your app.

Every setting is in [.env.example](../.env.example). The switch between the cloud API and a local
model server is `QALAM_LOCAL` (`off` or `on`). To keep pages on your own network, use a local server
(Ollama, LM Studio or Hugging Face TGI/vLLM) on the Docker host. Inside a container the host is `host.docker.internal`, which
needs `extra_hosts` (Docker 20.10+ on Linux):

```yaml
services:
  qalam:
    build: https://github.com/Hamzaswailem/Qalam-ocr.git#v0.1.0
    environment:
      QALAM_LOCAL: "on"
      QALAM_LOCAL_SERVER: "lmstudio"                        # or ollama (default), or huggingface (TGI/vLLM, port 8080)
      QALAM_LOCAL_URL: "http://host.docker.internal:1234"   # Ollama: http://host.docker.internal:11434
    extra_hosts:
      - "host.docker.internal:host-gateway"
    volumes:
      - ./qalam-storage:/app/storage
```

When `QALAM_LOCAL` is set and the chosen backend cannot run, `POST /api/v1/documents` answers 503
with one of `VISION_NOT_CONFIGURED`, `LOCAL_SERVER_UNAVAILABLE` or `LOCAL_MODEL_UNAVAILABLE`, and
stores nothing. The Python client raises these as `QalamError` with that `code`. Setups that do not set
`QALAM_LOCAL` accept the upload and show the problem as a `failed` document. See the README section
"Local mode".

On Linux, the container runs as uid 1000. If it can't write to `./qalam-storage`, run
`sudo chown -R 1000:1000 qalam-storage`.

## 2. Python: install the client

```bash
pip install "qalam-client @ git+https://github.com/Hamzaswailem/Qalam-ocr.git@v0.1.0#subdirectory=client"
```

In `requirements.txt`:

```
qalam-client @ git+https://github.com/Hamzaswailem/Qalam-ocr.git@v0.1.0#subdirectory=client
```

```python
import os
from qalam_client import QalamClient, OcrFailed

with QalamClient(os.environ["QALAM_URL"]) as qalam:
    try:
        markdown = qalam.transcribe("book.pdf", timeout=1800, delete_after=True)
    except OcrFailed as exc:
        print("OCR failed:", exc.document.error)
```

From an async app, such as a FastAPI route:

```python
from fastapi import FastAPI, UploadFile
from qalam_client import AsyncQalamClient

app = FastAPI()
qalam = AsyncQalamClient("http://qalam:8000")

@app.post("/books")
async def add_book(file: UploadFile):
    doc = await qalam.upload(await file.read(), filename=file.filename)
    return {"ocr_id": doc.id}          # check later with qalam.get(doc.id)
```

For long books, store `doc.id` and check `qalam.get(id)` later from a background job instead of
holding a request open. See [client/README.md](../client/README.md) for every method and exception.

## 3. Any other language: the REST API

The full contract is in [openapi.json](openapi.json). Feed it to a generator such as
`openapi-generator` or `openapi-typescript`, or call the routes directly:

```bash
curl -F file=@book.pdf -F model=qwen/qwen3-vl-8b-instruct http://qalam:8000/api/v1/documents
curl http://qalam:8000/api/v1/documents/<id>            # poll until "completed"
curl http://qalam:8000/api/v1/documents/<id>/markdown
```

Routes and error codes are listed in [API.md](API.md).

## Versions

- Pin a tag (`#v0.1.0` / `@v0.1.0`), not `main`, in both the Compose `build` and the client install.
- `/api/v1` only changes in backward-compatible ways: new optional fields and new routes. A breaking
  change would come as `/api/v2`.
- Server and client share one version number, and a client works with any server of the same major
  version.
