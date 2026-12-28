"""The committed docs/openapi.json must match the live API schema.

Other projects build against that file, so any API change has to be deliberate:
regenerate it with `./.venv/bin/python scripts/export_openapi.py` and review the diff.
"""
from __future__ import annotations

import json
from pathlib import Path

SNAPSHOT = Path(__file__).resolve().parent.parent / "docs" / "openapi.json"


def test_openapi_snapshot_is_current():
    from qalam.main import app

    assert SNAPSHOT.is_file(), "docs/openapi.json is missing: run scripts/export_openapi.py"
    committed = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    assert committed == app.openapi(), (
        "The API schema changed. Run scripts/export_openapi.py and commit docs/openapi.json."
    )


def test_client_and_server_versions_match():
    import qalam_client

    from qalam.core.config import Settings

    assert qalam_client.__version__ == Settings.model_fields["app_version"].default
