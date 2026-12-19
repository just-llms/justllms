"""Tests for public exception types."""

import builtins

from justllms.exceptions import JustLLMsTimeoutError, TimeoutError


def test_justllms_timeout_error_is_distinct_from_builtin():
    assert JustLLMsTimeoutError is not builtins.TimeoutError
    assert isinstance(JustLLMsTimeoutError("slow"), JustLLMsTimeoutError)
    assert not isinstance(JustLLMsTimeoutError("slow"), builtins.TimeoutError)


def test_timeout_error_alias_points_to_justllms_timeout_error():
    assert TimeoutError is JustLLMsTimeoutError


def test_timeout_error_carries_optional_seconds():
    exc = JustLLMsTimeoutError("deadline exceeded", timeout_seconds=30.5, provider="openai")
    assert exc.timeout_seconds == 30.5
    assert exc.provider == "openai"
