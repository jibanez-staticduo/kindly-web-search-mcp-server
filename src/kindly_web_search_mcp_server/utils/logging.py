from __future__ import annotations

import logging
import os

#: Loggers that report a client closing a Streamable HTTP stream mid-response.
CLOSED_RESOURCE_LOGGERS = (
    "mcp.server.streamable_http",
    "starlette.middleware.errors",
    "uvicorn.error",
)


class ClosedResourceFilter(logging.Filter):
    """Filter out expected ClosedResourceError messages from SSE transport.

    The SDK and uvicorn usually log these as a generic message ("Error in
    standalone SSE writer", "Exception in ASGI application") with the
    ``anyio.ClosedResourceError`` only in the attached traceback, so the
    exception type is checked as well as the message text.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        """Drop a record caused by a client closing its stream.

        Args:
            record: The log record being emitted.

        Returns:
            ``False`` for a closed-stream record, ``True`` otherwise.
        """
        exc = record.exc_info[1] if record.exc_info else None
        if exc is not None and type(exc).__name__ == "ClosedResourceError":
            return False
        msg = record.getMessage()
        return not ("ClosedResourceError" in msg or "Unexpected ASGI message" in msg)


def configure_logging() -> None:
    """
    Configure logging defaults for both local runs and MCP stdio hosts.

    Goals:
    - Avoid noisy third-party logs during tool execution (especially `httpx` request logs).
    - Keep configuration idempotent so hosts can override it safely.
    - Filter expected SSE transport errors that occur during normal concurrent operation.
    """
    root = logging.getLogger()

    # Only set up basicConfig if nothing configured yet (common for scripts).
    if not root.handlers:
        level = os.environ.get("LOG_LEVEL", "WARNING").upper()
        logging.basicConfig(level=getattr(logging, level, logging.WARNING))

    # Silence common noisy libraries unless the host explicitly configures them.
    noisy_loggers = (
        "httpx",
        "httpcore",
        "urllib3",
        "asyncio",
        "nodriver",
        "undetected_chromedriver",
    )
    for name in noisy_loggers:
        # `asyncio` can emit noisy warnings about slow callbacks in some environments.
        level = logging.ERROR if name == "asyncio" else logging.WARNING
        logging.getLogger(name).setLevel(level)

    # Filter expected SSE transport errors from starlette/mcp server/uvicorn,
    # once per logger so repeated configuration does not stack filters.
    for name in CLOSED_RESOURCE_LOGGERS:
        target = logging.getLogger(name)
        if not any(isinstance(f, ClosedResourceFilter) for f in target.filters):
            target.addFilter(ClosedResourceFilter())
