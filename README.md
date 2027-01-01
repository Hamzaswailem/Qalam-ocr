# Qalam OCR

An end-to-end OCR service for Arabic books. Upload a PDF and Qalam renders each page to an image,
sends it to a vision-language model with a prompt tuned for Arabic (tashkeel kept, RTL reading order,
headings, tables and footnotes), and gives you back Markdown. A REST API and a command-line tool use
the same pipeline.

- **Where pages go:** one line in `.env`, `QALAM_LOCAL`, decides. `QALAM_LOCAL=off` sends pages to
  the cloud API (OpenRouter, the default). `QALAM_LOCAL=on` keeps everything on your machine or
  network and uses a local model server: [Ollama](https://ollama.com),
  [LM Studio](https://lmstudio.ai) or a Hugging Face model served by TGI or vLLM. Nothing falls
  back silently from one mode to the other.
- **Storage:** local only. SQLite holds metadata and file paths; PDFs and Markdown are files under `storage/`.
- **No authentication.** Run it on a private network or behind your own gateway. Docker Compose
  publishes it on `127.0.0.1` only.

**Contents:** [Install and set up](#install-and-set-up) ·
[How it works](#how-it-works) · [Quick start](#quick-start-api-mode) ·
[One switch](#api-or-local-one-switch) · [Local mode](#local-mode) ·
[Using the API](#using-the-api) · [Command line](#command-line) ·
[Configuration](#configuration) · [Troubleshooting](#troubleshooting) ·
[Development](#development)

## Install and set up

Pick how to run Qalam, then where the pages should go. Every path ends at the same check: the
startup log line `Vision backend: mode=... provider=... model=...` and `GET /health`.

```mermaid
flowchart TD
    A([Start]) --> B{How do you want to run Qalam?}
    B -->|Docker| C["cp .env.example .env<br/>docker compose up -d --build"]
    B -->|Python venv| D["python3 -m venv .venv<br/>pip install -r requirements.txt<br/>cp .env.example .env"]
    C --> E{Where should pages go?}
    D --> E
    E -->|Cloud API| F["QALAM_LOCAL=off<br/>OPENROUTER_API_KEY=your key"]
    E -->|My own machine or GPU box| G["QALAM_LOCAL=on"]
    G --> H{Which local server?}
    H -->|Ollama| I["ollama pull qwen2.5vl:7b<br/>(default, no other line needed)"]
    H -->|LM Studio 0.4+| J["Load one vision model, start server :1234<br/>QALAM_LOCAL_SERVER=lmstudio"]
    H -->|Hugging Face| K["vllm serve ... --port 8080 or TGI docker<br/>QALAM_LOCAL_SERVER=huggingface"]
    I --> L{Server on another machine,<br/>or Qalam inside Docker?}
    J --> L
    K --> L
    L -->|Yes| M["QALAM_LOCAL_URL=http://&lt;ip or host.docker.internal&gt;:&lt;port&gt;"]
    L -->|No| N
    M --> N["Start / restart Qalam"]
    F --> N
    N --> O{"Startup log says<br/>Vision backend: ... ?"}
    O -->|ERROR: fix VAR in .env| P["Fix the named line,<br/>see Troubleshooting"]
    P --> N
    O -->|OK| Q(["Ready: curl http://127.0.0.1:8000/health"])
```

Step by step:

1. **Get the code and install.** With Docker you only need Docker; otherwise Python 3.13 and a venv
   (`python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt`).
2. **Create your settings.** `cp .env.example .env`. Never commit `.env`; it is git-ignored.
3. **Choose the mode** with one line: `QALAM_LOCAL=off` (cloud, needs `OPENROUTER_API_KEY`) or
   `QALAM_LOCAL=on` (local server; see [Local mode](#local-mode) for Ollama, LM Studio and Hugging Face).
4. **Start Qalam:** `docker compose up -d --build`, or
   `./.venv/bin/python -m uvicorn qalam.main:app --reload`.
5. **Check it.** The startup log shows one `Vision backend:` line with the mode, server and model.
   If something is wrong it shows `Vision backend not ready [CODE]: fix <VARIABLE> in .env: ...`;
   the server still starts so `/health` answers, and you fix that one line and restart.
6. **Use it** through the [REST API](#using-the-api), the [command line](#command-line), or the
   [Python client](#use-it-from-another-project).

## How it works

From the moment a PDF arrives to the Markdown you download:

```mermaid
flowchart LR
    U["PDF upload<br/>(API or CLI)"] --> P{"Backend ready?<br/>(preflight)"}
    P -->|"no, QALAM_LOCAL set"| X["503 with the .env line to fix<br/>(CLI: Error, exit 1)"]
    P -->|yes| S["Store PDF in storage/<br/>record provider + model"]
    S --> R["Render each page<br/>to PNG at QALAM_DPI"]
    R --> W["Send pages in parallel<br/>with the Arabic prompt"]
    W --> V{QALAM_LOCAL}
    V -->|off| C["OpenRouter<br/>(rate-limited, cost tracked)"]
    V -->|on| L["Local server<br/>Ollama · LM Studio · TGI/vLLM"]
    C --> M["Join pages into Markdown"]
    L --> M
    M --> D["Download .md<br/>status: completed"]
```

- **One switch, no fallback.** `QALAM_LOCAL` picks the destination. If the chosen backend cannot
  run, Qalam stops with a message naming the `.env` variable; it never sends pages to the other one.
- **Same model for the whole book.** The model is recorded at upload and used for every page, even
  if you load a different model in LM Studio or vLLM while a book is being read.
- **Retries, not failures.** Each page request retries timeouts, 429s and 5xx errors with backoff;
  one bad page does not fail the book.

The life of one document through the REST API:

```mermaid
sequenceDiagram
    autonumber
    participant App as Your app / curl
    participant Q as Qalam API
    participant W as Background worker
    participant M as Vision model
    App->>Q: POST /api/v1/documents (PDF)
    Q->>M: readiness check (local mode)
    Q-->>App: 201 {id, status: queued, provider, model}
    Q->>W: schedule OCR
    loop every page
        W->>M: page image + Arabic prompt
        M-->>W: Markdown for the page
    end
    W->>Q: status: completed
    App->>Q: GET /api/v1/documents/{id}
    Q-->>App: status: completed
    App->>Q: GET /api/v1/documents/{id}/markdown
    Q-->>App: book.md
```

## Quick start (API mode)

API mode sends each page image to OpenRouter. You need an API key from
[openrouter.ai](https://openrouter.ai/settings/keys).

### Docker

```bash
cp .env.example .env          # set OPENROUTER_API_KEY; QALAM_LOCAL=off is already there
docker compose up -d --build
curl http://127.0.0.1:8000/health
```

### Local venv

```bash
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
cp .env.example .env          # set OPENROUTER_API_KEY; QALAM_LOCAL=off is already there
./.venv/bin/python -m uvicorn qalam.main:app --reload
# Swagger UI: http://127.0.0.1:8000/docs
```

To keep pages on your own machine instead, see [Local mode](#local-mode).

## API or local: one switch

Write the switch in `.env`:

| Line | Where pages go |
|---|---|
| `QALAM_LOCAL=off` | the cloud API (OpenRouter) |
| `QALAM_LOCAL=on` | a local model server (Ollama by default) |

Accepted values are `on`, `off`, `true`, `false`, `1` and `0`, in any case. A restart applies the change.

You can keep the settings for both modes in the same file. Only the `QALAM_LOCAL` line differs
between the two files below, so going from one mode to the other means changing exactly one line:

API mode:

```ini
QALAM_LOCAL=off
OPENROUTER_API_KEY=sk-or-v1-your-key
OPENROUTER_MODEL=qwen/qwen3-vl-235b-a22b-instruct
QALAM_LOCAL_SERVER=lmstudio
QALAM_LOCAL_MODEL=qwen2.5-vl-7b-instruct
```

Local mode (LM Studio in this example):

```ini
QALAM_LOCAL=on
OPENROUTER_API_KEY=sk-or-v1-your-key
OPENROUTER_MODEL=qwen/qwen3-vl-235b-a22b-instruct
QALAM_LOCAL_SERVER=lmstudio
QALAM_LOCAL_MODEL=qwen2.5-vl-7b-instruct
```

In API mode the local lines are ignored, and in local mode the key line is ignored. When the chosen
mode cannot work (no key, server not running), Qalam says so and names the line to fix. It never
switches to the other mode on its own, so with `QALAM_LOCAL=on` no page leaves your network.

## Local mode

Set `QALAM_LOCAL=on`, then choose the server with `QALAM_LOCAL_SERVER` (`ollama`, the default,
`lmstudio` or `huggingface`). The address and the model have defaults for each server, so the common case needs no
other line.

| Server | `QALAM_LOCAL_SERVER` | Default address | Default model |
|---|---|---|---|
| Ollama | `ollama` (default) | `http://localhost:11434` | `qwen2.5vl:7b` |
| LM Studio | `lmstudio` | `http://localhost:1234` | the one vision model that is loaded |
| Hugging Face (TGI or vLLM) | `huggingface` | `http://localhost:8080` | the one model the server serves |

### Ollama

1. Install [Ollama](https://ollama.com) and start it.
2. Download a vision model: `ollama pull qwen2.5vl:7b`.
3. In `.env`:

```ini
QALAM_LOCAL=on
# QALAM_LOCAL_MODEL=qwen2.5vl:7b    # optional: another model you pulled
```

### LM Studio

You need LM Studio **0.4.0 or newer**. Qalam reads its model list from `/api/v1/models`, which older
versions do not have.

1. In LM Studio, download a vision model (one that accepts images, such as a Qwen-VL model).
2. Load exactly one vision model. Embedding and text-only models that are also loaded are ignored,
   but two loaded vision models are an error because Qalam cannot tell which one you want.
3. Start the local server (Developer tab, or `lms server start`). It listens on port 1234.
   Leave "Require authentication" off, because Qalam does not send a token.
4. In `.env`:

```ini
QALAM_LOCAL=on
QALAM_LOCAL_SERVER=lmstudio
# QALAM_LOCAL_MODEL=<model key>     # optional: skips the "use the loaded model" detection
```

Without `QALAM_LOCAL_MODEL`, Qalam asks LM Studio which vision model is loaded on every upload, so
swapping the loaded model between uploads works. If no vision model is loaded, Qalam says so.

### Hugging Face (TGI or vLLM)

Use this to run a Hugging Face model on your own machine or GPU box. Qalam talks to the server's
OpenAI-compatible API, so both Hugging Face's Text Generation Inference (TGI) and vLLM work. Both
are chosen with the same line, `QALAM_LOCAL_SERVER=huggingface`.

These servers do not tell Qalam whether a model can read images, so choosing a **vision model** is
your job. Pick one that accepts images, for example `Qwen/Qwen2.5-VL-7B-Instruct`. A text-only model
starts fine, but every page then fails with an error from the server.

Qalam never contacts huggingface.co and never downloads a model. The server you start does that, the
first time it runs. Once the weights are cached you can start it with `HF_HUB_OFFLINE=1` so that it
does not go online either.

1. Start a server with one vision model, on port 8080 (Qalam's default for this server; vLLM's own
   default port 8000 is Qalam's port).

   TGI (needs Docker and an NVIDIA GPU). TGI is in maintenance mode, and its maintainers recommend
   vLLM or SGLang for new setups:

   ```bash
   docker run --gpus all --shm-size 1g -p 8080:80 -v $PWD/hf-data:/data \
     ghcr.io/huggingface/text-generation-inference:3.3.5 \
     --model-id Qwen/Qwen2.5-VL-7B-Instruct
   ```

   vLLM:

   ```bash
   pip install vllm
   vllm serve Qwen/Qwen2.5-VL-7B-Instruct --port 8080 \
     --limit-mm-per-prompt '{"image":1,"video":0}' --max-model-len 32768
   ```

   A page rendered at the default `QALAM_DPI=300` can use about 11k input tokens, plus up to 4k
   output tokens, so keep `--max-model-len` at 32768 or more.

2. Check that it answers: `curl http://localhost:8080/v1/models`. Qalam needs that endpoint (TGI 2.3
   or newer, or vLLM).
3. In `.env`:

```ini
QALAM_LOCAL=on
QALAM_LOCAL_SERVER=huggingface
# QALAM_LOCAL_URL=http://localhost:8080   # default; set it when the server is elsewhere
# QALAM_LOCAL_MODEL=Qwen/Qwen2.5-VL-7B-Instruct   # needed only when the server serves several
```

- Without `QALAM_LOCAL_MODEL`, Qalam uses the one model the server lists on every upload, and
  refuses the upload when it serves none or several. A LoRA adapter counts as an extra model, so
  with adapters set `QALAM_LOCAL_MODEL`. If the model id is longer than 128 characters, give it a
  shorter name with vLLM's `--served-model-name`.
- TGI serves one model and ignores the model name in a request.
- No API key: Qalam does not send one. Start the server without `--api-key` (and without
  `VLLM_API_KEY`); otherwise Qalam stops with an error that says so.
- Each page asks for up to 4000 output tokens. If the server answers HTTP 422 or says the input is
  too long, raise its limits (for example `--max-model-len` for vLLM, or `--max-total-tokens` and
  `--max-input-tokens` for TGI) or render fewer pixels per page with `QALAM_DPI`.

### A GPU machine on your network

The local server may run on another machine, for example a workstation with a GPU. Point
`QALAM_LOCAL_URL` at it:

```ini
QALAM_LOCAL=on
QALAM_LOCAL_SERVER=ollama                    # or lmstudio, or huggingface
QALAM_LOCAL_URL=http://192.168.1.50:11434    # LM Studio: :1234, Hugging Face: :8080
```

- Ollama listens on `localhost` only by default. On the GPU machine start it with
  `OLLAMA_HOST=0.0.0.0`.
- In LM Studio, turn on "Serve on Local Network" in the server settings.
- For TGI the published port (`-p 8080:80`) is already reachable from the network. For vLLM pass
  `--host 0.0.0.0` to `vllm serve` to make sure it listens on all interfaces.
- Page images travel over plain HTTP. Use this only on a network you trust.
- Several pages are sent at once (`MAX_CONCURRENT_REQUESTS`, 3 by default). If one GPU struggles,
  lower it to 1 or 2.

### Docker

Inside a container, `localhost` is the container itself, not your computer. A server running on the
Docker host is reached at `host.docker.internal`. `docker-compose.yml` already maps that name with
`extra_hosts: ["host.docker.internal:host-gateway"]`. On Linux this needs Docker 20.10 or newer;
Docker Desktop on macOS and Windows provides the name itself.

```ini
# Ollama on the Docker host
QALAM_LOCAL=on
QALAM_LOCAL_URL=http://host.docker.internal:11434

# LM Studio on the Docker host
QALAM_LOCAL=on
QALAM_LOCAL_SERVER=lmstudio
QALAM_LOCAL_URL=http://host.docker.internal:1234

# Hugging Face (TGI or vLLM) on the Docker host
QALAM_LOCAL=on
QALAM_LOCAL_SERVER=huggingface
QALAM_LOCAL_URL=http://host.docker.internal:8080
```

On a Linux host the server must also accept connections from the Docker network: start Ollama with
`OLLAMA_HOST=0.0.0.0`, turn on "Serve on Local Network" in LM Studio, and start vLLM with
`--host 0.0.0.0` (explicit, so it listens on all interfaces).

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
./.venv/bin/python cli.py mybook.pdf --local                      # local server from .env (Ollama by default)
./.venv/bin/python cli.py mybook.pdf --local-server lmstudio      # LM Studio (implies --local)
./.venv/bin/python cli.py mybook.pdf --local-server huggingface   # TGI or vLLM, the served model
./.venv/bin/python cli.py mybook.pdf --api                        # cloud API, whatever .env says
./.venv/bin/python cli.py mybook.pdf --local --model qwen2.5vl:32b
```

| Flag | Meaning |
|---|---|
| `--local` / `--api` | Same as `QALAM_LOCAL=on` / `off`, for this run only. They exclude each other. |
| `--local-server ollama\|lmstudio\|huggingface` | Same as `QALAM_LOCAL_SERVER`. Implies `--local`, so it cannot be used with `--api`. |
| `--provider openrouter\|ollama\|lmstudio\|huggingface` | Older shortcut: `openrouter` means `--api`; the others mean `--local --local-server X`. |
| `--model` | Model for the active mode: `OPENROUTER_MODEL` in API mode, `QALAM_LOCAL_MODEL` in local mode. |

Flags win over `.env`. Before the first page the CLI checks that the chosen mode can work. If it
cannot, it prints `Error: ...` on stderr, names the `.env` line to fix, and exits with code 1. Wrong
or contradictory flags exit with code 2.

When run in a terminal, the CLI shows a live dashboard with progress, requests per second, retries
and ETA.

## Configuration

All settings come from environment variables or `.env`; [.env.example](.env.example) lists them
with their defaults.

| Variable | Values | Default | Meaning |
|---|---|---|---|
| `QALAM_LOCAL` | `on`, `off` | not set | The switch. `off` is the cloud API, `on` is a local server. |
| `QALAM_LOCAL_SERVER` | `ollama`, `lmstudio`, `huggingface` | `ollama` | Which local server, when local mode is on. |
| `QALAM_LOCAL_URL` | `http://host:port` | `http://localhost:11434` (Ollama), `http://localhost:1234` (LM Studio), `http://localhost:8080` (Hugging Face) | Where the local server is. |
| `QALAM_LOCAL_MODEL` | model name or key | Ollama: `qwen2.5vl:7b`; LM Studio: the loaded vision model; Hugging Face: the one served model (required when several) | Model for local mode. |
| `OPENROUTER_API_KEY` | key | none | Needed in API mode. |
| `OPENROUTER_MODEL` | model slug | `qwen/qwen3-vl-235b-a22b-instruct` | Model for API mode. |
| `MAX_CONCURRENT_REQUESTS` | number | `3` | Pages transcribed in parallel. |
| `REQUESTS_PER_MINUTE` | number | `20` | Cloud rate limit. Local runs are never limited. |
| `QALAM_DPI` | number | `300` | Page render resolution. |
| `QALAM_LOG_LEVEL` | `DEBUG` to `CRITICAL` | `INFO` | Log detail. |

Local mode reports no cost. At startup the log says which mode, server, address and model are in use,
and the `provider` and `model` fields of each document record them.

### Older `.env` files

An `.env` without `QALAM_LOCAL` keeps working as before: `VISION_PROVIDER=openrouter|ollama`,
`QALAM_OLLAMA_URL` and `QALAM_OLLAMA_MODEL` still decide. The new switch wins only when it is
written. A new `QALAM_LOCAL_URL` or `QALAM_LOCAL_MODEL` wins over its old Ollama name only when it is
written too. One difference in how problems show up: without `QALAM_LOCAL`, an upload is always
accepted and a problem (missing key, server not running) shows as a `failed` document and in the
startup log. With `QALAM_LOCAL` written, the upload is refused at once (HTTP 503) with the same message.

## Troubleshooting

The API answers a refused upload with `{"detail": {"code", "message"}}`. The message names the `.env`
line to fix. The server still starts when the settings are wrong, and it logs the same message at
startup.

| Code (HTTP 503) | Meaning | What to do |
|---|---|---|
| `VISION_NOT_CONFIGURED` | A setting is missing or invalid: no `OPENROUTER_API_KEY` in API mode, or a bad `QALAM_LOCAL`, `QALAM_LOCAL_SERVER` or URL value. | Fix the line named in the message, or set `QALAM_LOCAL=on` to use a local server. |
| `LOCAL_SERVER_UNAVAILABLE` | The local server cannot be reached, asks for a token or API key, is LM Studio older than 0.4.0, or is a TGI older than 2.3 (no `/v1/models`). | Start the server, fix `QALAM_LOCAL_URL` (in Docker use `host.docker.internal`; for vLLM use `--port 8080`, not Qalam's port 8000), start TGI or vLLM without `--api-key`, or update the server. |
| `LOCAL_MODEL_UNAVAILABLE` | LM Studio has no vision model loaded, or more than one; or a Hugging Face server serves no model or several (a LoRA adapter counts). | Load or serve exactly one vision model, or set `QALAM_LOCAL_MODEL`. |

## Development

```bash
./.venv/bin/pip install -r requirements-dev.txt
./.venv/bin/python -m pytest          # offline, no model calls
```

See [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
