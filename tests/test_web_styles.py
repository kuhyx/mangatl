"""The local web page takes its look from the vendored shared styles."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi.testclient import TestClient

from mangatl.storage.db import Database
from mangatl.web.app import create_app

if TYPE_CHECKING:
    from mangatl.config import Settings


def test_web_ui_styles(settings: Settings) -> None:
    """The index links the shared styles; only the four vendored parts are served."""
    # The real pipeline is built here, and it wants a font file (not read at start).
    settings.font_dir.mkdir(parents=True, exist_ok=True)
    (settings.font_dir / "any.ttf").touch()
    with TestClient(create_app(settings, database=Database(":memory:"))) as client:
        page = client.get("/").text
        for part in (
            "tokens.css",
            "components-controls.css",
            "components-content.css",
            "components-surfaces.css",
        ):
            assert f"/vendor/web-ui/{part}" in page
            response = client.get(f"/vendor/web-ui/{part}")
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/css")
        assert client.get("/vendor/web-ui/app.py").status_code == 404
