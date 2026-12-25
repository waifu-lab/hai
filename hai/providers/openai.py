from typing import Any, AsyncIterator, Dict, Optional, Tuple

from httpx import AsyncClient

from .providers import ProviderEmbedding, ProviderInfo, ProviderSTT, ProviderText, ProviderTTS, resolve_api_key
from .responses import ResponsesText

_API_KEY_ENV = ("OPENAI_API_KEY",)


class OpenAI(ProviderInfo):
    def __init__(
        self,
        name: str = "OpenAI",
        api_key: Optional[str] = None,
        base_url: str = "https://api.openai.com/v1",
    ):
        super().__init__(
            name=name,
            api_key=resolve_api_key(api_key, _API_KEY_ENV, "OpenAI"),
            base_url=base_url,
        )


def _check_temperature(temperature: Optional[float], reasoning_effort: Optional[str]) -> None:
    if reasoning_effort not in (None, "none") and temperature not in (None, 1):
        raise ValueError(f"Reasoning models only support temperature=1, got {temperature}.")


class OpenAIText(ResponsesText):
    """OpenAI models through the Responses API.

    For another service that offers ``/chat/completions``, use :class:`OpenAICompatibleText`.

    ``temperature`` and ``max_tokens`` are sent only when given. ``reasoning_effort`` is
    passed on as is; which values are accepted, and whether ``temperature`` is, depends on
    the model. Reasoning tokens count against ``max_tokens``. ``extra_params`` are
    Responses API fields.
    """

    def __init__(
        self,
        name: str = "OpenAI",
        api_key: Optional[str] = None,
        model: str = "gpt-4o-mini",
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stream: bool = False,
        max_retries: int = 3,
        timeout: float = 60.0,
        max_tool_rounds: int = 10,
        base_url: str = "https://api.openai.com/v1/responses",
        reasoning_effort: Optional[str] = None,
        extra_params: Optional[Dict[str, Any]] = None,
    ):
        _check_temperature(temperature, reasoning_effort)
        super().__init__(
            name=name,
            api_key=resolve_api_key(api_key, _API_KEY_ENV, "OpenAI"),
            model=model,
            base_url=base_url,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=stream,
            max_retries=max_retries,
            timeout=timeout,
            max_tool_rounds=max_tool_rounds,
        )
        self.reasoning_effort = reasoning_effort
        self.extra_params = extra_params or {}

    def _extra_payload(self) -> Dict[str, Any]:
        reasoning = {"reasoning": {"effort": self.reasoning_effort}} if self.reasoning_effort is not None else {}
        return {**reasoning, **self.extra_params}


class OpenAICompatibleText(ProviderText):
    """OpenAI-compatible chat completions at a full endpoint URL, using only an explicitly supplied key.

    The output limit is sent as ``max_completion_tokens``. Takes the remaining options of
    :class:`ProviderText` as keywords.
    """

    _max_tokens_field = "max_completion_tokens"

    def __init__(
        self,
        base_url: str,
        name: str = "OpenAICompatible",
        api_key: Optional[str] = None,
        model: str = "gpt-4o-mini",
        temperature: Optional[float] = None,
        reasoning_effort: Optional[str] = None,
        extra_params: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ):
        _check_temperature(temperature, reasoning_effort)
        super().__init__(name=name, api_key=api_key, base_url=base_url, model=model, temperature=temperature, **kwargs)
        self.reasoning_effort = reasoning_effort
        self.extra_params = extra_params or {}

    def _extra_payload(self) -> Dict[str, Any]:
        effort = {"reasoning_effort": self.reasoning_effort} if self.reasoning_effort is not None else {}
        return {**effort, **self.extra_params}


class OpenAIEmbedding(ProviderEmbedding):
    def __init__(
        self,
        name: str = "OpenAIEmbedding",
        api_key: Optional[str] = None,
        model: str = "text-embedding-3-small",
        base_url: str = "https://api.openai.com/v1/embeddings",
        max_retries: int = 3,
        timeout: float = 30.0,
    ):
        super().__init__(
            name=name,
            api_key=resolve_api_key(api_key, _API_KEY_ENV, "OpenAI"),
            model=model,
            base_url=base_url,
            max_retries=max_retries,
            timeout=timeout,
        )


class OpenAISTT(ProviderSTT):
    def __init__(
        self,
        name: str = "OpenAISTT",
        api_key: Optional[str] = None,
        model: str = "whisper-1",
        language: Optional[str] = None,
        temperature: float = 0.0,
        timeout: float = 60.0,
        base_url: str = "https://api.openai.com/v1/audio/transcriptions",
    ):
        super().__init__(
            name=name,
            api_key=resolve_api_key(api_key, _API_KEY_ENV, "OpenAI"),
            base_url=base_url,
            model=model,
            language=language,
            temperature=temperature,
            timeout=timeout,
        )


class OpenAITTS(ProviderTTS):
    """Text-to-speech through an OpenAI-compatible ``/audio/speech`` endpoint."""

    def __init__(
        self,
        name: str = "OpenAITTS",
        api_key: Optional[str] = None,
        model: str = "tts-1",
        voice: str = "nova",
        response_format: str = "mp3",
        speed: float = 1.0,
        timeout: float = 60.0,
        base_url: str = "https://api.openai.com/v1/audio/speech",
    ):
        super().__init__(name=name, base_url=base_url, timeout=timeout)
        self.api_key = resolve_api_key(api_key, _API_KEY_ENV, "OpenAI")
        self.model = model
        self.voice = voice
        self.response_format = response_format
        self.speed = speed

    def _request(self, text: str) -> Tuple[Dict[str, str], Dict[str, Any]]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": self.model,
            "input": text,
            "voice": self.voice,
            "response_format": self.response_format,
            "speed": self.speed,
        }
        return headers, payload

    async def synthesize(self, text: str) -> bytes:
        """Convert text to audio bytes in :attr:`response_format` (default mp3)."""
        headers, payload = self._request(text)
        async with AsyncClient(timeout=self.timeout) as client:
            response = await client.post(self.base_url, headers=headers, json=payload)
            response.raise_for_status()
            return response.content

    async def synthesize_stream(self, text: str, chunk_size: int = 4096) -> AsyncIterator[bytes]:
        """Stream audio synthesis."""
        headers, payload = self._request(text)
        async with AsyncClient(timeout=self.timeout) as client:
            async with client.stream("POST", self.base_url, headers=headers, json=payload) as response:
                response.raise_for_status()
                async for chunk in response.aiter_bytes(chunk_size):
                    if chunk:
                        yield chunk
