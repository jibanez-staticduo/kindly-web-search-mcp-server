"""Cover the filter that keeps a client's closed stream out of the error log.

A client that drops a Streamable HTTP stream mid-response makes the MCP SDK and
uvicorn log an error whose message is generic ("Error in standalone SSE writer",
"Exception in ASGI application"); the ``anyio.ClosedResourceError`` is only in
the attached traceback. The deployment saw these on every reconnect.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import anyio

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kindly_web_search_mcp_server.utils.logging import (
    CLOSED_RESOURCE_LOGGERS,
    ClosedResourceFilter,
    configure_logging,
)


def _record(msg: str, exc: BaseException | None = None) -> logging.LogRecord:
    """Build an ERROR record, with ``exc`` attached as its traceback when given.

    Args:
        msg: The record's message.
        exc: The exception to attach, or ``None``.

    Returns:
        The record.
    """
    exc_info = (type(exc), exc, None) if exc is not None else None
    return logging.LogRecord("mcp.server.streamable_http", logging.ERROR, __file__, 1, msg, None, exc_info)


def test_a_closed_stream_reported_only_in_the_traceback_is_dropped() -> None:
    """Drop the SDK's generic message when its exception is a closed stream."""
    record = _record("Error in standalone SSE writer", anyio.ClosedResourceError())
    assert ClosedResourceFilter().filter(record) is False


def test_a_closed_stream_named_in_the_message_is_dropped() -> None:
    """Keep dropping the form the filter was written for."""
    assert ClosedResourceFilter().filter(_record("anyio.ClosedResourceError")) is False


def test_any_other_error_is_kept() -> None:
    """Never hide an error that is not a closed stream."""
    record = _record("Exception in ASGI application", RuntimeError("boom"))
    assert ClosedResourceFilter().filter(record) is True
    assert ClosedResourceFilter().filter(_record("Error in standalone SSE writer")) is True


def test_configuring_twice_installs_one_filter_per_logger() -> None:
    """Keep ``configure_logging`` idempotent, as its docstring promises."""
    configure_logging()
    configure_logging()
    for name in CLOSED_RESOURCE_LOGGERS:
        filters = [f for f in logging.getLogger(name).filters if isinstance(f, ClosedResourceFilter)]
        assert len(filters) == 1, name
