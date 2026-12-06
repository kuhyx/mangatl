"""Tests for the translation and typesetting adapters, and ``require``.

None of the heavy ML dependencies are installed. Every adapter imports them
lazily inside the call site, so each test injects a fake module into
``sys.modules`` and exercises the real adapter code against it.
"""

from __future__ import annotations

import importlib
import sys
import types
from typing import TYPE_CHECKING, Any

import pytest
from PIL import Image

from conftest import (
    FakeHttpClient,
    FakeInpainter,
    FakeOcr,
    FakeResponse,
    FakeTranslator,
    FakeTypesetter,
    ScriptedBackend,
    lines_reply,
)
from mangatl.adapters import require
from mangatl.adapters.detect import YoloBubbleDetector
from mangatl.adapters.translate_libre import LibreTranslateTranslator
from mangatl.adapters.translate_llm import HttpChatBackend, LlmTranslator
from mangatl.adapters.typeset import PillowTypesetter, wrap_text
from mangatl.domain.models import Box, GlossaryEntry, Page, Stage, TextRegion
from mangatl.pipeline import Pipeline

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from types import ModuleType

    from mangatl.config import Settings


def _raise_missing(real: Callable[..., ModuleType]) -> Callable[..., ModuleType]:
    """Wrap ``import_module`` so ``onnxruntime`` looks uninstalled.

    Args:
        real: The genuine ``importlib.import_module``.

    Returns:
        A replacement that fails for onnxruntime and defers otherwise.
    """

    def _import(name: str, package: str | None = None) -> ModuleType:
        if name == "onnxruntime":
            msg = "No module named 'onnxruntime'"
            raise ModuleNotFoundError(msg)
        return real(name, package)

    return _import


class TestWrapText:
    """Greedy pixel-width wrapping."""

    def test_empty(self) -> None:
        """Empty."""
        assert wrap_text("   ", 100, len) == []

    def test_single_line_fits(self) -> None:
        """Single line fits."""
        assert wrap_text("a b", 100, lambda s: len(s) * 1.0) == ["a b"]

    def test_wraps_on_overflow(self) -> None:
        """Wraps on overflow."""
        assert wrap_text("aa bb cc", 5, lambda s: len(s) * 1.0) == ["aa bb", "cc"]

    def test_oversized_word_gets_own_line(self) -> None:
        """Oversized word gets own line."""
        assert wrap_text("aa enormous bb", 4, lambda s: len(s) * 1.0) == ["aa", "enormous", "bb"]


class TestPillowTypesetter:
    """Font fitting and rendering."""

    def test_renders_text(self, page_image: Path, font_file: Path, tmp_path: Path) -> None:
        """Renders text."""
        out = tmp_path / "render.png"
        regions = [TextRegion(id="a", box=Box(40, 40, 300, 300), target_text="Hello there")]
        assert PillowTypesetter(font_file).render(page_image, regions, out) == out
        assert out.exists()

    def test_skips_blank_text(self, page_image: Path, font_file: Path, tmp_path: Path) -> None:
        """Skips blank text."""
        out = tmp_path / "render.png"
        regions = [TextRegion(id="a", box=Box(40, 40, 300, 300), target_text="   ")]
        PillowTypesetter(font_file).render(page_image, regions, out)
        with Image.open(page_image) as before, Image.open(out) as after:
            assert before.convert("RGB").tobytes() == after.convert("RGB").tobytes()

    def test_skips_region_too_small_for_min_font(
        self,
        page_image: Path,
        font_file: Path,
        tmp_path: Path,
    ) -> None:
        """Skips region too small for min font."""
        out = tmp_path / "render.png"
        regions = [TextRegion(id="a", box=Box(0, 0, 9, 9), target_text="Extremely long sentence")]
        PillowTypesetter(font_file).render(page_image, regions, out)
        assert out.exists()

    def test_uses_polygon_when_present(
        self,
        page_image: Path,
        font_file: Path,
        tmp_path: Path,
    ) -> None:
        """Uses polygon when present."""
        out = tmp_path / "render.png"
        regions = [
            TextRegion(
                id="a",
                box=Box(40, 40, 300, 300),
                polygon=((40, 40), (300, 40), (300, 300), (40, 300)),
                target_text="Hi",
            ),
        ]
        assert PillowTypesetter(font_file).render(page_image, regions, out) == out


class TestHttpChatBackend:
    """OpenAI-compatible chat plumbing."""

    def test_chat_returns_content(self, settings: Settings) -> None:
        """Chat returns content."""
        client = FakeHttpClient([FakeResponse({"choices": [{"message": {"content": "hi"}}]})])
        backend = HttpChatBackend(settings, client=client)
        assert backend.chat("sys", "user") == "hi"
        url, body = client.requests[0]
        assert url.endswith("/chat/completions")
        assert body["model"] == settings.llm_model
        assert body["messages"][0]["role"] == "system"

    def test_chat_raises_without_choices(self, settings: Settings) -> None:
        """Chat raises without choices."""
        client = FakeHttpClient([FakeResponse({"choices": []})])
        with pytest.raises(RuntimeError, match="no choices"):
            HttpChatBackend(settings, client=client).chat("s", "u")

    def test_chat_propagates_http_error(self, settings: Settings) -> None:
        """Chat propagates http error."""
        client = FakeHttpClient([FakeResponse({}, status=500)])
        with pytest.raises(RuntimeError, match="HTTP 500"):
            HttpChatBackend(settings, client=client).chat("s", "u")

    def test_lazy_client_creation(
        self,
        settings: Settings,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Lazy client creation."""
        made: list[float] = []

        def client_factory(*, timeout: float) -> FakeHttpClient:
            """Fake client factory used by the tests."""
            made.append(timeout)
            return FakeHttpClient([FakeResponse({"choices": [{"message": {"content": "ok"}}]})])

        module = types.ModuleType("httpx")
        module.Client = client_factory  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "httpx", module)
        assert HttpChatBackend(settings).chat("s", "u") == "ok"
        assert made == [settings.llm_timeout_s]


class TestLlmTranslator:
    """The recommended translation backend."""

    def test_translate_page(self, settings: Settings) -> None:
        """Translate page."""
        backend = ScriptedBackend([lines_reply(["Hello"]), lines_reply(["Hello there"])])
        translator = LlmTranslator(settings, backend=backend)
        assert translator.translate_page(["こんにちは"]) == ["Hello there"]
        assert translator.name == "local-llm"

    def test_glossary_flows_into_prompt(self, settings: Settings) -> None:
        """Glossary flows into prompt."""
        backend = ScriptedBackend([lines_reply(["Nii-san"]), lines_reply(["Nii-san"])])
        translator = LlmTranslator(settings, backend=backend)
        translator.translate_page(["兄"], glossary=[GlossaryEntry(source="兄", target="Nii-san")])
        assert "Nii-san" in backend.prompts[0][1]

    def test_critique_disabled_by_settings(self, settings: Settings) -> None:
        """Critique disabled by settings."""
        settings.critique_pass = False
        backend = ScriptedBackend([lines_reply(["Hello"])])
        assert LlmTranslator(settings, backend=backend).translate_page(["あ"]) == ["Hello"]
        assert len(backend.prompts) == 1


class TestLibreTranslateTranslator:
    """The offline fallback."""

    def test_translate_lines(self, settings: Settings) -> None:
        """Translate lines."""
        client = FakeHttpClient(
            [FakeResponse({"translatedText": "Hello"}), FakeResponse({"translatedText": "Bye"})],
        )
        translator = LibreTranslateTranslator(settings, client=client)
        assert translator.translate_page(["こんにちは", "またね"]) == ["Hello", "Bye"]
        assert translator.name == "libretranslate"
        assert client.requests[0][1]["source"] == "ja"

    def test_blank_lines_skipped(self, settings: Settings) -> None:
        """Blank lines skipped."""
        client = FakeHttpClient([FakeResponse({"translatedText": "Hello"})])
        translator = LibreTranslateTranslator(settings, client=client)
        assert translator.translate_page(["  ", "こんにちは"]) == ["", "Hello"]

    def test_glossary_applied_post_hoc(self, settings: Settings) -> None:
        """Glossary applied post hoc."""
        client = FakeHttpClient([FakeResponse({"translatedText": "Hello 兄 there"})])
        translator = LibreTranslateTranslator(settings, client=client)
        out = translator.translate_page(
            ["兄"],
            glossary=[
                GlossaryEntry(source="兄", target="Nii-san"),
                GlossaryEntry(source="お兄ちゃん", target="Onii-chan"),
            ],
        )
        assert out == ["Hello Nii-san there"]

    def test_missing_translated_text_key(self, settings: Settings) -> None:
        """Missing translated text key."""
        client = FakeHttpClient([FakeResponse({})])
        assert LibreTranslateTranslator(settings, client=client).translate_page(["あ"]) == [""]

    def test_lazy_client_creation(
        self,
        settings: Settings,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Lazy client creation."""

        def client_factory(*, timeout: float) -> FakeHttpClient:
            """Fake client factory used by the tests."""
            del timeout
            return FakeHttpClient([FakeResponse({"translatedText": "Hi"})])

        module = types.ModuleType("httpx")
        module.Client = client_factory  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "httpx", module)
        assert LibreTranslateTranslator(settings).translate_page(["あ"]) == ["Hi"]

    def test_context_is_ignored(self, settings: Settings) -> None:
        """Context is ignored."""
        client = FakeHttpClient([FakeResponse({"translatedText": "Hi"})])
        translator = LibreTranslateTranslator(settings, client=client)
        assert translator.translate_page(["あ"], context=["ignored"]) == ["Hi"]


def test_fake_response_json_passthrough() -> None:
    """The test double itself must behave, or the tests above prove nothing."""
    response: Any = FakeResponse({"a": 1})
    response.raise_for_status()
    assert response.json() == {"a": 1}


class TestRequire:
    """The optional-dependency guard.

    Regression cover for a real defect: ``ModuleNotFoundError`` subclasses
    ``ImportError``, which is *not* among the exceptions
    :meth:`mangatl.pipeline.Pipeline.run` catches. Without this guard a machine
    missing the ``[ml]`` extra returned an unhandled 500 instead of a failed
    page. The rest of the suite cannot catch that, because every other test
    injects a fake into ``sys.modules`` so the import always succeeds.
    """

    def test_returns_the_module_when_present(self) -> None:
        """A module that is installed comes back unchanged."""
        assert require("json") is sys.modules["json"]

    def test_missing_module_becomes_runtime_error(self) -> None:
        """A missing module raises RuntimeError, not ImportError."""
        with pytest.raises(RuntimeError, match=r"not installed.*'ml' extra") as caught:
            require("mangatl_definitely_not_installed")
        assert isinstance(caught.value.__cause__, ImportError)

    def test_error_names_the_extra(self) -> None:
        """The message tells the user which extra to install."""
        with pytest.raises(RuntimeError, match=r"pip install -e '\.\[vision\]'"):
            require("mangatl_definitely_not_installed", extra="vision")

    def test_missing_dependency_fails_the_page_not_the_request(
        self,
        settings: Settings,
        page_image: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """End to end: no onnxruntime installed means a FAILED page, not a 500."""
        monkeypatch.delitem(sys.modules, "onnxruntime", raising=False)
        monkeypatch.setattr(importlib, "import_module", _raise_missing(importlib.import_module))
        pipeline = Pipeline(
            detector=YoloBubbleDetector(settings),
            ocr=FakeOcr(),
            translator=FakeTranslator(),
            inpainter=FakeInpainter(),
            typesetter=FakeTypesetter(),
        )
        page = Page(id="p", width=400, height=600)
        result = pipeline.run(page_image, page, out_dir=tmp_path)
        assert result.page.stage is Stage.FAILED
        assert "onnxruntime" in (result.page.error or "")
        assert result.rendered_path is None
