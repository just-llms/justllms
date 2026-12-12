"""Tests for message validation."""

import pytest

from justllms.core.models import Message, Role
from justllms.exceptions import ValidationError
from justllms.utils.validators import validate_messages


def test_validate_messages_rejects_empty_user_message_object() -> None:
    """Pre-built Message instances must go through the same checks as dicts."""
    messages = [
        Message(role=Role.USER, content=""),
    ]
    with pytest.raises(ValidationError, match="content cannot be empty"):
        validate_messages(messages)


def test_validate_messages_accepts_tool_result_with_empty_content() -> None:
    messages = [
        Message(role=Role.USER, content="run tool"),
        Message(role=Role.TOOL, content="", tool_call_id="call_1"),
    ]
    validated = validate_messages(messages)
    assert len(validated) == 2
    assert validated[1].tool_call_id == "call_1"


def test_validate_messages_accepts_assistant_tool_calls_without_content() -> None:
    tool_calls = [
        {"id": "call_1", "type": "function", "function": {"name": "fn", "arguments": "{}"}}
    ]
    messages = [
        Message(role=Role.USER, content="hi"),
        Message(role=Role.ASSISTANT, content="", tool_calls=tool_calls),
    ]
    validated = validate_messages(messages)
    assert validated[1].tool_calls == tool_calls
