"""One call for other apps: a page picture in, the same page in English out.

Kartka uses it, on this PC and from the phone. Nothing is kept: the page lives
in a temporary folder for as long as the call runs.
"""

from __future__ import annotations

import base64
import binascii
import io
import json
import tempfile
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urljoin

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response
from PIL import Image, UnidentifiedImageError

from mangatl.domain.models import Page
from mangatl.quality.glossary import Glossary

if TYPE_CHECKING:
    from collections.abc import Callable

    from mangatl.config import Settings
    from mangatl.pipeline import Pipeline

MODEL_WAIT_S = 120.0
WEBP_MAX_SIDE = 16383

HTTP_BAD_REQUEST = 400
HTTP_PAYLOAD_TOO_LARGE = 413
HTTP_NO_TEXT = 422
HTTP_SERVER_ERROR = 500
HTTP_MODEL_DOWN = 503


def model_ready(base_url: str, wait_s: float = MODEL_WAIT_S) -> bool:
    """Wait for the language model; it answers 503 while it loads."""
    health = urljoin(base_url, "/health")
    end = time.monotonic() + wait_s
    while True:
        try:
            if httpx.get(health, timeout=3.0).status_code != HTTP_MODEL_DOWN:
                return True
        except httpx.HTTPError:
            pass
        if time.monotonic() >= end:
            return False
        time.sleep(0.5)


def picture_of(body: bytes, content_type: str) -> bytes:
    """Take the picture out of a request.

    The phone's relay carries text only, so JSON ``{"image": base64}`` works
    next to the plain bytes.
    """
    if not content_type.startswith("application/json"):
        return body
    try:
        return base64.b64decode(json.loads(body)["image"], validate=True)
    except (binascii.Error, KeyError, TypeError, ValueError) as exc:
        raise HTTPException(HTTP_BAD_REQUEST, "no picture in the request") from exc


def packed(path: Path) -> tuple[bytes, str]:
    """Shrink the finished page: a PNG is too heavy for the phone's relay."""
    out = io.BytesIO()
    with Image.open(path) as img:
        page = img.convert("RGB")
    if max(page.size) > WEBP_MAX_SIDE:
        page.save(out, "JPEG", quality=90)
        return out.getvalue(), "image/jpeg"
    page.save(out, "WEBP", quality=90)
    return out.getvalue(), "image/webp"


def register_letter_route(
    app: FastAPI,
    config: Settings,
    engine: Pipeline,
    glossary_path: Path,
    ready: Callable[[str], bool] = model_ready,
) -> None:
    """Attach ``POST /api/letter``."""
    one_at_a_time = threading.Lock()

    def letter(picture: bytes) -> Response:
        with tempfile.TemporaryDirectory(prefix="mangatl-") as folder:
            stored = Path(folder) / "page"
            stored.write_bytes(picture)
            try:
                with Image.open(stored) as img:
                    page = Page(id="page", width=img.width, height=img.height)
            except (UnidentifiedImageError, OSError) as exc:
                raise HTTPException(HTTP_BAD_REQUEST, "not a readable image") from exc
            if not ready(config.llm_base_url):
                raise HTTPException(HTTP_MODEL_DOWN, "the language model does not start")
            try:
                with one_at_a_time:
                    result = engine.run(
                        stored,
                        page,
                        out_dir=Path(folder),
                        glossary=Glossary.load(glossary_path).entries,
                    )
            except httpx.HTTPError as exc:
                raise HTTPException(HTTP_MODEL_DOWN, "the language model broke off") from exc
            if result.rendered_path is None:
                raise HTTPException(HTTP_SERVER_ERROR, result.page.error)
            if not result.page.translatable:
                raise HTTPException(HTTP_NO_TEXT, "no text on this page")
            body, kind = packed(result.rendered_path)
            return Response(body, media_type=kind)

    @app.post("/api/letter")
    async def letter_page(request: Request) -> Response:
        """Letter one page in English and answer with the picture."""
        body = await request.body()
        picture = picture_of(body, request.headers.get("content-type", ""))
        if len(picture) > config.max_upload_bytes:
            raise HTTPException(HTTP_PAYLOAD_TOO_LARGE, "file too large")
        return await run_in_threadpool(letter, picture)
