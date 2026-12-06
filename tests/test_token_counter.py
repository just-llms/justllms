"""Tests for token counter encoding selection."""

import pytest

from justllms.core.models import Message, Role
from justllms.utils.token_counter import TokenCounter, count_tokens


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


def test_count_tokens_accepts_message_objects() -> None:
    dict_total = count_tokens(
        [
            {"role": "user", "content": "hello"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                    }
                ],
            },
        ]
    )
    message_total = count_tokens(
        [
            Message(role=Role.USER, content="hello"),
            Message(
                role=Role.ASSISTANT,
                content="",
                tool_calls=[
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                    }
                ],
            ),
        ]
    )
    assert message_total == dict_total
    assert message_total > count_tokens([{"role": "user", "content": "hello"}])
