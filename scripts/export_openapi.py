"""Write the live API schema to docs/openapi.json.

    ./.venv/bin/python scripts/export_openapi.py

Run it after any API change and commit the result; tests/test_openapi_snapshot.py
fails until the file matches.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# The schema must not depend on whoever runs this: ignore any local .env.
from qalam.core.config import Settings  # noqa: E402

Settings.model_config["env_file"] = None

from qalam.main import app  # noqa: E402

OUT = ROOT / "docs" / "openapi.json"


def main() -> None:
    OUT.write_text(json.dumps(app.openapi(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
