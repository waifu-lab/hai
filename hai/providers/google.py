from typing import Any, AsyncIterator, Awaitable, Callable, Dict, List, Optional, Tuple, Union

import httpx
from httpx import AsyncClient

from hai.tool import Tool

from .providers import TEXT_TIMEOUT, ProviderEmbedding, ProviderInfo, ProviderText, resolve_api_key

_API_KEY_ENV = ("GEMINI_API_KEY", "GOOGLE_API_KEY")


class Google(ProviderInfo):
    def __init__(
        self,
        name: str = "Google",
        api_key: Optional[str] = None,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
    ):
        super().__init__(
            name=name,
            api_key=resolve_api_key(api_key, _API_KEY_ENV, "Google"),
            base_url=base_url,
        )

    async def models(self) -> List[str]:
        """Model ids without the ``models/`` prefix, e.g. ``gemini-2.5-flash``. Follows every result page."""
        names: List[str] = []
        params: Dict[str, Any] = {"pageSize": 1000}
        async with AsyncClient(timeout=30.0) as client:
            while True:
                response = await client.get(
                    f"{self.base_url}/models",
                    headers={"x-goog-api-key": self.api_key},
                    params=params,
                )
                response.raise_for_status()
                res = response.json()
                names.extend(item["name"].removeprefix("models/") for item in res.get("models", []))
                page_token = res.get("nextPageToken")
                if not page_token:
                    return names
                params["pageToken"] = page_token


def _take_signatures(message: Dict[str, Any]) -> Dict[str, Any]:
    """Move signed tool calls to ``reasoning_content``, leaving plain Chat calls that any provider accepts."""
    tool_calls = message.get("tool_calls") or []
    signed = [call for call in tool_calls if "extra_content" in call]
    if not signed:
        return message
    plain = [{key: value for key, value in call.items() if key != "extra_content"} for call in tool_calls]
    return {**message, "tool_calls": plain, "reasoning_content": signed}


def _put_signatures(message: Dict[str, Any]) -> Dict[str, Any]:
    """Undo :func:`_take_signatures` for every call that is still the one that was signed."""
    message = dict(message)
    received = message.pop("reasoning_content", None)
    if isinstance(received, list) and message.get("tool_calls"):  # a string is raw reasoning of another API
        signed = {call["id"]: call for call in received}
        message["tool_calls"] = [
            signed[call["id"]] if signed.get(call["id"], {}).get("function") == call["function"] else call
            for call in message["tool_calls"]
        ]
    return message


class GoogleText(ProviderText):
    """Gemini through its OpenAI-compatible endpoint.

    Gemini 3 and later sign their tool calls and reject a conversation that continues without
    the signatures. ``reasoning`` holds the signed calls, which replace the matching calls of
    the message when sent back.

    ``temperature`` and ``max_tokens`` are sent only when given. ``reasoning_effort`` is passed
    on as is; which values are accepted depends on the model.
    """

    def __init__(
        self,
        name: str = "Google",
        api_key: Optional[str] = None,
        model: str = "gemini-3.5-flash-lite",
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stream: bool = False,
        max_retries: int = 3,
        timeout: Union[float, httpx.Timeout] = TEXT_TIMEOUT,
        max_tool_rounds: int = 10,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        reasoning_effort: Optional[str] = None,
        extra_params: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            name=name,
            api_key=resolve_api_key(api_key, _API_KEY_ENV, "Google"),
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
        effort = {"reasoning_effort": self.reasoning_effort} if self.reasoning_effort is not None else {}
        return {**effort, **self.extra_params}

    def _build_payload(self, messages: List[Dict[str, Any]], tools: Optional[List[Tool]]) -> Dict[str, Any]:
        payload = super()._build_payload(messages, tools)
        payload["messages"] = [_put_signatures(message) for message in payload["messages"]]
        return payload

    def _parse_response(self, data: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[str], Dict[str, int]]:
        message, finish_reason, usage = super()._parse_response(data)
        return _take_signatures(message), finish_reason, usage

    async def _parse_stream(
        self,
        lines: AsyncIterator[str],
        emit: Callable[[str], Awaitable[None]],
    ) -> Tuple[Dict[str, Any], Optional[str], Dict[str, int]]:
        message, finish_reason, usage = await super()._parse_stream(lines, emit)
        return _take_signatures(message), finish_reason, usage


class GoogleEmbedding(ProviderEmbedding):
    def __init__(
        self,
        name: str = "GoogleEmbedding",
        api_key: Optional[str] = None,
        model: str = "gemini-embedding-001",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/embeddings",
        max_retries: int = 3,
        timeout: float = 30.0,
    ):
        super().__init__(
            name=name,
            api_key=resolve_api_key(api_key, _API_KEY_ENV, "Google"),
            model=model,
            base_url=base_url,
            max_retries=max_retries,
            timeout=timeout,
        )
