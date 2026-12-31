"""Ends the server when nobody used it for a while.

The language model holds about 10 GB of the graphics card, and its unit stops
together with this one.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    from starlette.types import ASGIApp, Receive, Scope, Send


class IdleWatch:
    """Wraps the app, counts its calls and knows when the last one ended."""

    def __init__(self, app: ASGIApp, limit_s: float) -> None:
        """Watch ``app``; it may sit unused for ``limit_s`` seconds."""
        self._app = app
        self._limit_s = limit_s
        self._running = 0
        self._last = time.monotonic()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Pass the call on. The server's own start and stop do not count."""
        if scope["type"] == "lifespan":
            await self._app(scope, receive, send)
            return
        self._running += 1
        try:
            await self._app(scope, receive, send)
        finally:
            self._running -= 1
            self._last = time.monotonic()

    @property
    def idle(self) -> bool:
        """Whether the limit has passed with no call running."""
        return self._running == 0 and time.monotonic() - self._last >= self._limit_s

    def wait(self, stop: Callable[[], None], step_s: float = 5.0) -> None:
        """Block until the server is idle, then call ``stop``."""
        while not self.idle:
            time.sleep(step_s)
        stop()
