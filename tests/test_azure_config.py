"""Tests for Azure OpenAI provider configuration."""

import pytest

from justllms.core.models import ProviderConfig
from justllms.providers import get_provider_class
from justllms.providers.azure_openai import AzureOpenAIProvider


def test_azure_provider_alias_registered():
    assert get_provider_class("azure") is get_provider_class("azure_openai")


def test_azure_accepts_api_base_as_endpoint():
    provider = AzureOpenAIProvider(
        ProviderConfig(
            name="azure_openai",
            api_key="test-key",
            api_base="https://my-res.openai.azure.com/",
        )
    )
    assert provider.azure_base_url == "https://my-res.openai.azure.com"
    assert provider.resource_name == "my-res"


def test_azure_accepts_base_url_as_endpoint():
    provider = AzureOpenAIProvider(
        ProviderConfig(
            name="azure_openai",
            api_key="test-key",
            base_url="https://contoso.openai.azure.com",
        )
    )
    assert provider.azure_base_url == "https://contoso.openai.azure.com"
    assert provider.resource_name == "contoso"


def test_azure_requires_location_hint():
    with pytest.raises(ValueError, match="endpoint', 'api_base', 'base_url', or 'resource_name'"):
        AzureOpenAIProvider(ProviderConfig(name="azure_openai", api_key="test-key"))
