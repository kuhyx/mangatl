"""Tests for the one-call route that Kartka uses, and for the idle switch-off."""

from __future__ import annotations

import asyncio
import base64
import io
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from conftest import (
    FakeDetector,
    FakeInpainter,
    FakeOcr,
    FakeTranslator,
    FakeTypesetter,
)
from mangatl.pipeline import Pipeline
from mangatl.web import letter
from mangatl.web.idle import IdleWatch
from mangatl.web.letter import model_ready, packed, register_letter_route

if TYPE_CHECKING:
    from mangatl.config import Settings


class DrawnTypesetter(FakeTypesetter):
    """Leaves a real picture, as the true one does."""

    def render(self, image_path: Path, regions: Any, out_path: Path) -> None:
        """Draw a plain page."""
        del image_path, regions
        Image.new("RGB", (40, 60), "white").save(out_path)


def client_of(settings: Settings, *, ready: bool = True, **parts: Any) -> TestClient:
    """An app with only this route, over fakes."""
    fakes: dict[str, Any] = {
        "detector": FakeDetector(),
        "ocr": FakeOcr(),
        "translator": FakeTranslator(),
        "inpainter": FakeInpainter(),
        "typesetter": DrawnTypesetter(),
    }
    app = FastAPI()
    register_letter_route(
        app,
        settings,
        Pipeline(**{**fakes, **parts}),
        settings.data_dir / "glossary.json",
        ready=lambda _url: ready,
    )
    return TestClient(app)


def test_plain_bytes_come_back_as_a_small_picture(settings: Settings, page_image: Path) -> None:
    """The desktop sends the bytes themselves; nothing of the page is kept."""
    answer = client_of(settings).post("/api/letter", content=page_image.read_bytes())
    assert answer.status_code == 200
    assert answer.headers["content-type"] == "image/webp"
    with Image.open(io.BytesIO(answer.content)) as img:
        assert img.size == (40, 60)
    assert not list(settings.upload_dir.iterdir())
    assert not list(settings.render_dir.iterdir())


def test_the_phone_sends_the_picture_as_text(settings: Settings, page_image: Path) -> None:
    """The relay carries text bodies only, with a JSON content type."""
    text = base64.b64encode(page_image.read_bytes()).decode("ascii")
    answer = client_of(settings).post("/api/letter", json={"image": text})
    assert answer.status_code == 200


@pytest.mark.parametrize("body", [b"{", b"[]", b'{"image": 3}', b'{"image": "*"}', b"{}"])
def test_broken_json_is_refused(settings: Settings, body: bytes) -> None:
    """No picture in it: 400, not a crash."""
    head = {"content-type": "application/json"}
    assert client_of(settings).post("/api/letter", content=body, headers=head).status_code == 400


def test_what_goes_wrong_has_its_own_code(settings: Settings, page_image: Path) -> None:
    """Kartka tells these apart."""
    page = page_image.read_bytes()

    class Silent(FakeOcr):
        def read(self, image_path: Path, box: Any) -> str:
            del image_path, box
            return ""

    class Gone(FakeTranslator):
        def translate_page(self, *_a: Any, **_k: Any) -> list[str]:
            msg = "gone"
            raise httpx.ConnectError(msg)

    class Wrong(FakeTranslator):
        def translate_page(self, *_a: Any, **_k: Any) -> list[str]:
            return []

    def code(content: bytes = page, **parts: Any) -> int:
        return client_of(settings, **parts).post("/api/letter", content=content).status_code

    assert code(b"no picture") == 400
    assert code(ready=False) == 503
    assert code(translator=Gone()) == 503
    assert code(translator=Wrong()) == 500
    assert code(ocr=Silent()) == 422
    settings.max_upload_bytes = 10
    assert code() == 413


def test_a_long_strip_is_a_jpeg(tmp_path: Path) -> None:
    """WebP ends at 16383 pixels a side; a webtoon strip can be longer."""
    long = tmp_path / "long.png"
    Image.new("L", (4, 17000), "white").save(long)
    assert packed(long)[1] == "image/jpeg"


def test_the_model_is_ready_once_it_stops_saying_503(monkeypatch: pytest.MonkeyPatch) -> None:
    """First no answer, then loading, then ready."""
    seen: list[str] = []

    def get(url: str, **_k: Any) -> httpx.Response:
        seen.append(url)
        if len(seen) == 1:
            msg = "refused"
            raise httpx.ConnectError(msg)
        return httpx.Response(503 if len(seen) == 2 else 200)

    monkeypatch.setattr(letter.httpx, "get", get)
    monkeypatch.setattr(letter.time, "sleep", lambda _s: None)
    assert model_ready("http://127.0.0.1:8081/v1")
    assert seen == ["http://127.0.0.1:8081/health"] * 3
    seen[1:] = []
    assert not model_ready("http://127.0.0.1:8081/v1", wait_s=0)


def test_the_server_ends_only_when_no_call_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """A long page must not be cut off by the idle limit."""
    now = [0.0]
    monkeypatch.setattr("mangatl.web.idle.time.monotonic", lambda: now[0])
    during: list[bool] = []

    async def app(scope: Any, receive: Any, send: Any) -> None:
        del receive, send
        now[0] += 100
        if scope["type"] == "http":
            during.append(watch.idle)

    watch = IdleWatch(app, 10)
    asyncio.run(watch({"type": "http"}, None, None))  # type: ignore[arg-type]
    assert during == [False]
    assert not watch.idle
    asyncio.run(watch({"type": "lifespan"}, None, None))  # type: ignore[arg-type]
    assert watch.idle
    stopped: list[str] = []
    watch.wait(lambda: stopped.append("stop"))
    assert stopped == ["stop"]


def test_json_of_the_phone_matches_the_bridge() -> None:
    """The body Kartka builds, byte for byte."""
    assert letter.picture_of(json.dumps({"image": "YWI="}).encode(), "application/json") == b"ab"
