# qalam-client

Python client for the [Qalam OCR](../README.md) service. It sends a PDF and gets back Markdown. Its
only dependency is `httpx`.

```bash
pip install "qalam-client @ git+https://github.com/Hamzaswailem/Qalam-ocr.git@v0.1.0#subdirectory=client"
```

## One call

```python
from qalam_client import QalamClient

with QalamClient("http://qalam:8000") as qalam:
    markdown = qalam.transcribe("book.pdf", timeout=1800)
```

`transcribe` uploads the file, waits for OCR, and returns the Markdown. Pass `delete_after=True` to
remove the document from the server afterwards, and `model="..."` to use a different vision model for
this file.

## Step by step

```python
with QalamClient("http://qalam:8000") as qalam:
    doc = qalam.upload("book.pdf")                    # path, bytes or a binary file
    doc = qalam.wait(doc.id, timeout=1800,
                     on_progress=lambda d: print(d.status, d.progress))
    markdown = qalam.download_markdown(doc.id)
    qalam.update_markdown(doc.id, markdown.replace("خطا", "خطأ"))
    qalam.download_pdf(doc.id, "copy.pdf")
    page = qalam.list(status="completed", limit=20)
    qalam.delete(doc.id)
```

## Async (FastAPI and similar)

```python
from qalam_client import AsyncQalamClient

async with AsyncQalamClient("http://qalam:8000") as qalam:
    markdown = await qalam.transcribe(await file.read(), filename=file.filename)
```

## Errors

Every exception subclasses `QalamError`, which has `.code`, `.message` and `.status`.

| Exception | When |
|---|---|
| `DocumentNotFound` | Unknown id |
| `NotReady` | Markdown requested before OCR completed |
| `UnsupportedFile` / `FileTooLarge` | The upload was rejected |
| `OcrFailed` | OCR ended as `failed`; `.document.error` says why |
| `WaitTimeout` | `wait`/`transcribe` ran out of time; the job keeps running on the server |
| `QalamConnectionError` | The service couldn't be reached |

`timeout=` on the client is per HTTP request. `timeout=` on `wait`/`transcribe` covers the whole OCR job,
which can take minutes for a long book.
