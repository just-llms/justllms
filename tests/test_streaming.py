"""Tests for shared streaming helpers."""

from typing import Any

import httpx
import pytest

from justllms.core.streaming import StreamChunk, parse_sse_stream
from justllms.exceptions import ProviderError
from justllms.exceptions import TimeoutError as JustLLMsTimeoutError


def _noop_parse(_line: str) -> StreamChunk | None:
    return None


class _RaisingStreamContext:
    def __init__(self, exc: BaseException) -> None:
        self._exc = exc

    def __enter__(self) -> Any:
        raise self._exc

    def __exit__(self, *args: Any) -> bool:
        return False


class _FakeStreamClient:
    def __init__(self, stream_exc: BaseException) -> None:
        self._stream_exc = stream_exc

    def __enter__(self) -> "_FakeStreamClient":
        return self

    def __exit__(self, *args: Any) -> bool:
        return False

    def stream(self, *args: Any, **kwargs: Any) -> _RaisingStreamContext:
        return _RaisingStreamContext(self._stream_exc)


def test_parse_sse_stream_wraps_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    timeout_exc = httpx.ReadTimeout("read timed out")
    monkeypatch.setattr(
        "justllms.core.streaming.httpx.Client",
        lambda *a, **kw: _FakeStreamClient(timeout_exc),
    )

    with pytest.raises(JustLLMsTimeoutError) as exc_info:
        list(
            parse_sse_stream(
                "http://example.com/v1/chat",
                {"stream": True},
                {},
                parse_chunk_fn=_noop_parse,
                timeout=12.5,
                error_prefix="OpenAI streaming request",
            )
        )

    assert exc_info.value.timeout_seconds == 12.5
    assert "OpenAI streaming request timed out" in exc_info.value.message


def test_parse_sse_stream_preserves_non_timeout_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "justllms.core.streaming.httpx.Client",
        lambda *a, **kw: _FakeStreamClient(httpx.ConnectError("refused")),
    )

    with pytest.raises(ProviderError) as exc_info:
        list(
            parse_sse_stream(
                "http://example.com/v1/chat",
                {"stream": True},
                {},
                parse_chunk_fn=_noop_parse,
            )
        )

    assert "failed" in exc_info.value.message
