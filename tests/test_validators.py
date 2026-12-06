"""Tests for message validation helpers."""

import pytest

from justllms.core.models import Message, Role
from justllms.exceptions import ValidationError
from justllms.utils.validators import validate_messages


def test_validate_messages_rejects_empty_user_message_object() -> None:
    with pytest.raises(ValidationError, match="content cannot be empty"):
        validate_messages([Message(role=Role.USER, content="")])


def test_validate_messages_allows_assistant_tool_call_without_content() -> None:
    messages = validate_messages(
        [
            Message(role=Role.USER, content="weather?"),
            Message(
                role=Role.ASSISTANT,
                content="",
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "{}"},
                    }
                ],
            ),
        ]
    )
    assert len(messages) == 2
    assert messages[1].tool_calls is not None


def test_validate_messages_allows_tool_result_with_empty_content() -> None:
    messages = validate_messages(
        [
            Message(role=Role.USER, content="hi"),
            Message(role=Role.TOOL, content="", tool_call_id="call_1"),
        ]
    )
    assert messages[-1].role == Role.TOOL
