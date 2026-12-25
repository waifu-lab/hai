from typing import Any, Dict, Literal, Optional, Type

from hai.providers.anthropic import Anthropic, AnthropicText
from hai.providers.google import Google, GoogleEmbedding, GoogleText
from hai.providers.gptsovits import GPTSoVITS, GPTSoVITSTTS
from hai.providers.ollama import Ollama, OllamaText
from hai.providers.openai import (
    OpenAI,
    OpenAICompatibleText,
    OpenAIEmbedding,
    OpenAISTT,
    OpenAIText,
    OpenAITTS,
)
from hai.providers.providers import (
    ProviderEmbedding,
    ProviderInfo,
    ProviderSTT,
    ProviderText,
    ProviderTTS,
    ResponseError,
    StreamInterruptedError,
    ToolLoopLimitError,
    TurnResult,
    resolve_api_key,
)

PROVIDER_REGISTRY: Dict[str, Dict[str, Type[Any]]] = {
    "openai": {
        "info": OpenAI,
        "text": OpenAIText,
        "embedding": OpenAIEmbedding,
        "stt": OpenAISTT,
        "tts": OpenAITTS,
    },
    "openai_compatible": {"text": OpenAICompatibleText},
    "anthropic": {
        "info": Anthropic,
        "text": AnthropicText,
    },
    "google": {
        "info": Google,
        "text": GoogleText,
        "embedding": GoogleEmbedding,
    },
    "ollama": {
        "info": Ollama,
        "text": OllamaText,
    },
    "gptsovits": {
        "info": GPTSoVITS,
        "tts": GPTSoVITSTTS,
    },
}

PROVIDERS = list(PROVIDER_REGISTRY)
TEXT_PROVIDERS = [name for name, implementations in PROVIDER_REGISTRY.items() if "text" in implementations]


def create_text_provider(
    provider: Literal["openai", "openai_compatible", "anthropic", "google", "ollama"],
    model: str,
    api_key: Optional[str] = None,
    *,
    base_url: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    stream: bool = False,
    reasoning_effort: Optional[str] = None,
    extra_params: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> ProviderText:
    """Create a text provider with a unified interface.

    `openai` uses the Responses API. Any other service with a chat completions endpoint
    is `openai_compatible`, which only sends an API key when explicitly supplied.

    `base_url` overrides the full endpoint URL and is required for `openai_compatible`.

    `temperature` and `max_tokens` are left to the API when None.

    `reasoning_effort`:
    - OpenAI and OpenAI-compatible endpoints: passed on as is, see the model's documentation for its values
    - Anthropic: mapped to `thinking.budget_tokens` (low=1024, medium=4096, high=16000)

    Use `extra_params` to inject provider-specific raw payload fields.
    """
    if provider not in PROVIDER_REGISTRY:
        raise ValueError(f"Unknown provider '{provider}'. Choose from {TEXT_PROVIDERS}.")
    cls = PROVIDER_REGISTRY[provider].get("text")
    if cls is None:
        raise ValueError(f"Provider '{provider}' has no text implementation.")

    init_kwargs: Dict[str, Any] = {"model": model, "stream": stream, **kwargs}
    if temperature is not None:
        init_kwargs["temperature"] = temperature
    if max_tokens is not None:
        init_kwargs["max_tokens"] = max_tokens
    if api_key is not None:
        init_kwargs["api_key"] = api_key
    if base_url is not None:
        init_kwargs["base_url"] = base_url
    if provider in ("openai", "openai_compatible", "anthropic"):
        init_kwargs["reasoning_effort"] = reasoning_effort
        init_kwargs["extra_params"] = extra_params or {}

    return cls(**init_kwargs)


__all__ = [
    "PROVIDERS",
    "TEXT_PROVIDERS",
    "PROVIDER_REGISTRY",
    "create_text_provider",
    "ProviderInfo",
    "ProviderText",
    "ProviderSTT",
    "ProviderTTS",
    "ProviderEmbedding",
    "TurnResult",
    "StreamInterruptedError",
    "ResponseError",
    "ToolLoopLimitError",
    "resolve_api_key",
    "OpenAI",
    "OpenAIText",
    "OpenAICompatibleText",
    "OpenAIEmbedding",
    "OpenAISTT",
    "OpenAITTS",
    "Anthropic",
    "AnthropicText",
    "Google",
    "GoogleText",
    "GoogleEmbedding",
    "Ollama",
    "OllamaText",
    "GPTSoVITS",
    "GPTSoVITSTTS",
]
