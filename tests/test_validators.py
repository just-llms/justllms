"""Tests for message validation helpers."""

import pytest

from justllms.core.models import Message, Role
from justllms.exceptions import ValidationError
from justllms.utils.validators import validate_messages


def test_validate_message_instances_rejects_empty_user_content() -> None:
    with pytest.raises(ValidationError, match="content cannot be empty"):
        validate_messages([Message(role=Role.USER, content="   ")])


def test_validate_message_instances_allows_assistant_tool_calls_without_content() -> None:
    messages = validate_messages(
        [
            Message(role=Role.USER, content="hi"),
            Message(
                role=Role.ASSISTANT,
                content="",
                tool_calls=[{"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
            ),
        ]
    )
    assert len(messages) == 2
    assert messages[1].tool_calls is not None


def test_validate_message_instances_requires_user_turn() -> None:
    with pytest.raises(ValidationError, match="at least one user message"):
        validate_messages([Message(role=Role.SYSTEM, content="rules")])