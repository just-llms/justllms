"""Tests that catalogued model prices are per 1k tokens, not per million."""

import pytest

from justllms.providers.azure_openai import AzureOpenAIProvider
from justllms.providers.openai import OpenAIProvider

# Prices are USD per 1k tokens (see ModelInfo.cost_per_1k_* and
# BaseProvider.estimate_cost). The most expensive model catalogued is
# gpt-5.4-pro at 0.03 prompt / 0.18 completion per 1k, so anything near or
# above this ceiling is a per-million figure entered in a per-1k field.
MAX_COST_PER_1K_TOKENS = 0.25


@pytest.mark.parametrize(
    "provider_class", [OpenAIProvider, AzureOpenAIProvider], ids=["openai", "azure_openai"]
)
def test_model_prices_are_per_1k_tokens(provider_class):
    for model_name, info in provider_class.MODELS.items():
        for field in ("cost_per_1k_prompt_tokens", "cost_per_1k_completion_tokens"):
            cost = getattr(info, field)
            if cost is None:
                continue
            assert 0 <= cost < MAX_COST_PER_1K_TOKENS, (
                f"{info.provider}/{model_name} {field}={cost} looks like a "
                "per-million price in a per-1k field"
            )
