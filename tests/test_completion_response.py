"""Tests for CompletionResponse serialization."""

from justllms.core.completion import CompletionResponse
from justllms.core.models import Choice, Message, Role, Usage


def test_to_dict_includes_tool_message_fields() -> None:
    response = CompletionResponse(
        id="resp-1",
        model="gpt-4o-mini",
        choices=[
            Choice(
                index=0,
                message=Message(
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
                finish_reason="tool_calls",
            )
        ],
        usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        provider="openai",
    )

    data = response.to_dict()
    message = data["choices"][0]["message"]

    assert message["role"] == "assistant"
    assert message["tool_calls"][0]["id"] == "call_1"


def test_to_dict_includes_tool_execution_metadata() -> None:
    response = CompletionResponse(
        id="resp-2",
        model="gpt-4o-mini",
        choices=[
            Choice(
                index=0,
                message=Message(role=Role.ASSISTANT, content="Done."),
                finish_reason="stop",
            )
        ],
        provider="openai",
    )
    response.tools_used = ["get_weather"]
    response.tool_execution_cost = 0.001

    data = response.to_dict()

    assert data["tools_used"] == ["get_weather"]
    assert data["tool_execution_cost"] == 0.001
