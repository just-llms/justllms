"""Tests for CompletionResponse serialization."""

from justllms.core.completion import CompletionResponse
from justllms.core.models import Choice, Message, Role, Usage
from justllms.tools.models import ToolCall, ToolExecutionEntry, ToolResult, ToolResultStatus


def test_completion_response_to_dict_includes_tool_message_fields() -> None:
    tool_calls = [
        {
            "id": "call_abc",
            "type": "function",
            "function": {"name": "get_weather", "arguments": "{}"},
        }
    ]
    message = Message(
        role=Role.ASSISTANT,
        content="",
        tool_calls=tool_calls,
    )
    response = CompletionResponse(
        id="resp-1",
        model="gpt-4",
        choices=[Choice(index=0, message=message, finish_reason="tool_calls")],
        usage=Usage(prompt_tokens=1, completion_tokens=2, total_tokens=3, estimated_cost=0.01),
        provider="openai",
    )
    response.tools_used = ["get_weather"]

    data = response.to_dict()
    choice_message = data["choices"][0]["message"]
    assert choice_message["role"] == "assistant"
    assert choice_message["tool_calls"] == tool_calls
    assert data["tools_used"] == ["get_weather"]
    assert data["usage"]["estimated_cost"] == 0.01


def test_create_standard_choice_preserves_tool_call_id_and_tool_name() -> None:
    from justllms.core.base import BaseProvider
    from justllms.core.models import ProviderConfig

    class _Stub(BaseProvider):
        @property
        def name(self) -> str:
            return "stub"

        def complete(self, messages, model, timeout=None, **kwargs):
            raise NotImplementedError

        def get_available_models(self):
            return {}

    provider = _Stub(ProviderConfig(name="stub"))
    choice = provider._create_standard_choice(
        {
            "role": Role.TOOL,
            "content": "ok",
            "tool_call_id": "call_1",
            "tool_name": "lookup",
        }
    )
    assert choice.message.tool_call_id == "call_1"
    assert choice.message.tool_name == "lookup"


def test_completion_response_to_dict_serializes_tool_execution_history() -> None:
    entry = ToolExecutionEntry(
        iteration=1,
        tool_call=ToolCall(id="call_1", name="add"),
        tool_result=ToolResult(
            tool_call_id="call_1",
            result=3,
            status=ToolResultStatus.SUCCESS,
            execution_time_ms=12.5,
            cost=0.001,
        ),
    )
    message = Message(role=Role.ASSISTANT, content="done")
    response = CompletionResponse(
        id="resp-2",
        model="gpt-4",
        choices=[Choice(index=0, message=message, finish_reason="stop")],
    )
    response.tool_execution_history = [entry]
    response.tool_execution_cost = 0.001

    data = response.to_dict()
    assert data["tool_execution_cost"] == 0.001
    assert len(data["tool_execution_history"]) == 1
    assert data["tool_execution_history"][0]["tool_call"]["name"] == "add"
