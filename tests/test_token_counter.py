"""Tests for token counter encoding selection and message tokenization."""

import pytest

from justllms.core.base import BaseProvider
from justllms.core.models import Message, ProviderConfig, Role
from justllms.utils.token_counter import TokenCounter


def test_encoding_uses_longest_matching_prefix() -> None:
    """Versioned model IDs should match the most specific prefix."""
    counter = TokenCounter()

    gpt4o_encoding = counter._get_encoding("gpt-4o-2024-08-06")
    if gpt4o_encoding is None:
        pytest.skip("tiktoken encodings unavailable (offline environment)")

    gpt4_encoding = counter._get_encoding("gpt-4-turbo-2024-04-09")
    gpt5_encoding = counter._get_encoding("gpt-5-mini-2025-01-01")

    assert gpt4_encoding is not None
    assert gpt5_encoding is not None

    assert gpt4o_encoding.name == "o200k_base"
    assert gpt4_encoding.name == "cl100k_base"
    assert gpt5_encoding.name == "o200k_base"


def test_count_messages_tokens_includes_tool_fields() -> None:
    counter = TokenCounter()
    base_messages = [{"role": "user", "content": "hi"}]
    tool_messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city":"NYC"}'},
                }
            ],
        },
        {
            "role": "tool",
            "content": "72F and sunny",
            "tool_call_id": "call_1",
            "tool_name": "get_weather",
        },
    ]

    base_count = counter.count_messages_tokens(base_messages, model=None)
    tool_count = counter.count_messages_tokens(tool_messages, model=None)

    assert tool_count > base_count


class _StubProvider(BaseProvider):
    @property
    def name(self) -> str:
        return "stub"

    def complete(self, messages, model, timeout=None, **kwargs):
        raise NotImplementedError

    def get_available_models(self):
        return {}


def test_format_messages_base_includes_tool_name() -> None:
    provider = _StubProvider(ProviderConfig(name="stub"))
    formatted = provider._format_messages_base(
        [
            Message(role=Role.USER, content="run"),
            Message(
                role=Role.TOOL,
                content="ok",
                tool_call_id="call_1",
                tool_name="lookup",
            ),
        ]
    )
    assert formatted[1]["tool_call_id"] == "call_1"
    assert formatted[1]["tool_name"] == "lookup"
