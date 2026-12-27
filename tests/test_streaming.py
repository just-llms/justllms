"""Tests for shared streaming helpers and provider stream timeouts."""

from typing import Any

import httpx
import pytest

from justllms.core.streaming import StreamChunk, parse_sse_stream, raise_stream_transport_error
from justllms.exceptions import ProviderError
from justllms.exceptions import TimeoutError as JustLLMsTimeoutError
from justllms.providers.ollama import OllamaProvider
from justllms.core.models import ProviderConfig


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


def test_raise_stream_transport_error_maps_timeout() -> None:
    timeout_exc = httpx.ReadTimeout("read timed out")
    with pytest.raises(JustLLMsTimeoutError) as exc_info:
        raise_stream_transport_error(
            timeout_exc, error_prefix="Test streaming request", timeout=9.0
        )
    assert exc_info.value.timeout_seconds == 9.0
    assert "Test streaming request timed out" in exc_info.value.message


def test_raise_stream_transport_error_maps_other_errors() -> None:
    with pytest.raises(ProviderError) as exc_info:
        raise_stream_transport_error(httpx.ConnectError("refused"), error_prefix="Test")
    assert "Test failed" in exc_info.value.message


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


def test_ollama_stream_wraps_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = OllamaProvider(ProviderConfig(name="ollama", base_url="http://localhost:11434"))
    timeout_exc = httpx.ReadTimeout("read timed out")
    monkeypatch.setattr(
        "justllms.providers.ollama.httpx.Client",
        lambda *a, **kw: _FakeStreamClient(timeout_exc),
    )

    stream_iter = provider._stream_ollama_response(
        "http://localhost:11434/api/chat",
        {"stream": True},
        {},
        timeout=5.0,
    )
    with pytest.raises(JustLLMsTimeoutError) as exc_info:
        next(stream_iter)

    assert exc_info.value.timeout_seconds == 5.0
    assert "Ollama streaming request timed out" in exc_info.value.message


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
