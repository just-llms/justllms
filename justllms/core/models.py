from enum import Enum
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, ConfigDict, Field


class Role(str, Enum):
    """Message role enumeration."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    FUNCTION = "function"
    TOOL = "tool"


class Message(BaseModel):
    """Unified message format for all providers."""

    model_config = ConfigDict(extra="allow")

    role: Role
    content: Union[str, List[Dict[str, Any]]]
    name: Optional[str] = None
    function_call: Optional[Dict[str, Any]] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    tool_call_id: Optional[str] = None  # Required for OpenAI/Azure tool results
    tool_name: Optional[str] = None  # Used by Ollama tool results (role="tool")


class Usage(BaseModel):
    """Token usage statistics."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost: Optional[float] = None


def merge_usages(*parts: Optional["Usage"]) -> Optional["Usage"]:
    """Combine usage from multiple LLM turns (e.g. a tool-calling loop).

    Token counts are summed. ``estimated_cost`` is summed when any input usage
    sets it; missing costs in individual turns count as zero.
    """
    present = [usage for usage in parts if usage is not None]
    if not present:
        return None

    prompt_tokens = sum(usage.prompt_tokens for usage in present)
    completion_tokens = sum(usage.completion_tokens for usage in present)
    total_tokens = sum(usage.total_tokens for usage in present)
    estimated_cost: Optional[float] = None
    if any(usage.estimated_cost is not None for usage in present):
        estimated_cost = sum(usage.estimated_cost or 0.0 for usage in present)

    return Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        estimated_cost=estimated_cost,
    )


class Choice(BaseModel):
    """Response choice."""

    index: int
    message: Message
    finish_reason: Optional[str] = None
    logprobs: Optional[Dict[str, Any]] = None


class ModelInfo(BaseModel):
    """Information about a model."""

    name: str
    provider: str
    max_tokens: Optional[int] = None
    max_context_length: Optional[int] = None
    supports_functions: bool = False
    supports_vision: bool = False

    cost_per_1k_prompt_tokens: Optional[float] = None
    cost_per_1k_completion_tokens: Optional[float] = None
    latency_ms_per_token: Optional[float] = None
    tags: List[str] = Field(default_factory=list)


class ProviderConfig(BaseModel):
    """Configuration for a provider instance.

    Unified configuration model that combines settings from config files
    and runtime provider requirements. Supports both application config
    fields and provider-specific settings.
    """

    model_config = ConfigDict(extra="allow")

    name: str
    api_key: Optional[str] = None
    enabled: bool = True
    api_base: Optional[str] = None
    base_url: Optional[str] = None
    api_version: Optional[str] = None
    organization: Optional[str] = None
    timeout: Optional[float] = None
    max_retries: int = 3
    retry_delay: float = 1.0
    rate_limit: Optional[int] = None
    headers: Dict[str, str] = Field(default_factory=dict)
    deployment_mapping: Dict[str, str] = Field(default_factory=dict)

    # Tool-related configuration
    native_tools: Optional[Dict[str, Any]] = None
    """Configuration for provider-native tools (e.g., Google Search for Gemini)."""

    def model_post_init(self, __context: Any) -> None:
        """Handle alternative field names and normalize configuration."""
        if self.base_url and not self.api_base:
            self.api_base = self.base_url
        elif self.api_base and not self.base_url:
            self.base_url = self.api_base
