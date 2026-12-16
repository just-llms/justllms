"""Tests for usage accounting in tool-calling flows."""

from typing import Any, Dict, List, Optional

import pytest

from justllms import Client
from justllms.core.base import BaseProvider, BaseResponse
from justllms.core.models import (
    Choice,
    Message,
    ModelInfo,
    ProviderConfig,
    Role,
    Usage,
    merge_usages,
)
from justllms.tools import tool


@tool
def _noop_tool_for_usage_tests() -> str:
    """Module-level no-op tool (picklable / thread-fallback friendly)."""
    return "ok"


class TestMergeUsages:
    def test_merge_empty(self) -> None:
        assert merge_usages(None, None) is None

    def test_merge_sums_tokens_and_cost(self) -> None:
        first = Usage(prompt_tokens=100, completion_tokens=10, total_tokens=110, estimated_cost=0.1)
        second = Usage(prompt_tokens=50, completion_tokens=20, total_tokens=70, estimated_cost=0.2)
        merged = merge_usages(first, second)
        assert merged is not None
        assert merged.prompt_tokens == 150
        assert merged.completion_tokens == 30
        assert merged.total_tokens == 180
        assert merged.estimated_cost == pytest.approx(0.3)


class TwoStepToolProvider(BaseProvider):
    """Returns a tool call on the first LLM turn, then a normal answer."""

    requires_api_key = False
    supports_tools = True

    def __init__(self) -> None:
        super().__init__(ProviderConfig(name="fake"))
        self.llm_calls = 0

    @property
    def name(self) -> str:
        return "fake"

    def get_available_models(self) -> Dict[str, ModelInfo]:
        return {
            "fake-model": ModelInfo(
                name="fake-model",
                provider="fake",
                cost_per_1k_prompt_tokens=0.01,
                cost_per_1k_completion_tokens=0.02,
            )
        }

    def get_tool_adapter(self):
        from justllms.tools.adapters.openai import OpenAIToolAdapter

        return OpenAIToolAdapter()

    def complete(
        self,
        messages: List[Message],
        model: str,
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> BaseResponse:
        raise NotImplementedError("use complete_with_tools in tests")

    def complete_with_tools(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
        model: str = "",
        tool_choice: Optional[Any] = None,
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> BaseResponse:
        self.llm_calls += 1
        if self.llm_calls == 1:
            usage = Usage(prompt_tokens=100, completion_tokens=10, total_tokens=110)
            message = Message(
                role=Role.ASSISTANT,
                content="",
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "noop", "arguments": "{}"},
                    }
                ],
            )
            finish_reason = "tool_calls"
        else:
            usage = Usage(prompt_tokens=40, completion_tokens=20, total_tokens=60)
            message = Message(role=Role.ASSISTANT, content="all done")
            finish_reason = "stop"

        return BaseResponse(
            id=f"resp-{self.llm_calls}",
            model=model,
            choices=[Choice(index=0, message=message, finish_reason=finish_reason)],
            usage=usage,
        )


class TestToolLoopUsage:
    def test_tool_loop_aggregates_llm_usage(self) -> None:
        provider = TwoStepToolProvider()
        client = Client(config={"providers": {}}, providers={"fake": provider})

        response = client.completion.create(
            messages=[{"role": "user", "content": "run tool"}],
            provider="fake",
            model="fake-model",
            tools=[_noop_tool_for_usage_tests],
            execute_tools=True,
        )

        assert provider.llm_calls == 2
        assert response.usage is not None
        assert response.usage.prompt_tokens == 140
        assert response.usage.completion_tokens == 30
        assert response.usage.total_tokens == 170

        expected_cost = 140 / 1000 * 0.01 + 30 / 1000 * 0.02
        assert response.usage.estimated_cost == pytest.approx(expected_cost)
        assert client.usage.total_tokens == 170
        assert client.usage.total_cost == pytest.approx(expected_cost)
