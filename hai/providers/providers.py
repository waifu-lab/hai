import asyncio
import email.utils
import inspect
import json
import logging
import os
import time
import warnings
from abc import abstractmethod
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union

import httpx
from httpx import AsyncClient
from pydantic import BaseModel

from hai.core import BaseNode
from hai.tool import Tool, run_tool_calls

logger = logging.getLogger(__name__)


def _parse_retry_after(value: Optional[str]) -> Optional[float]:
    """Seconds to wait from a ``Retry-After`` header (delta-seconds or HTTP date)."""
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        retry_at = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, retry_at.timestamp() - time.time())


class ResponseError(RuntimeError):
    """The API answered with HTTP 200 and then reported that generating the response failed."""

    def __init__(self, code: Optional[str], message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


# RemoteProtocolError: the server closed the connection mid-response (common while streaming)
_TRANSPORT_ERRORS = (
    httpx.NetworkError,
    httpx.TimeoutException,
    httpx.RemoteProtocolError,
    httpx.HTTPStatusError,
    ResponseError,
)


# Counterparts of 429 and 5xx in a response that started with HTTP 200: OpenAI's, then Anthropic's
_RETRYABLE_CODES = (
    "server_error",
    "rate_limit_exceeded",
    "api_error",
    "overloaded_error",
    "rate_limit_error",
    "timeout_error",
)


# A reasoning model may send nothing for minutes, and a retry would be billed again
TEXT_TIMEOUT = httpx.Timeout(600.0, connect=10.0)


class StreamInterruptedError(Exception):
    """A streaming turn failed after some content had already been passed to ``on_chunk``.

    Not retried here: a retry would re-send text the caller has already shown.
    ``partial_content`` is what was streamed before the failure; the caller decides
    whether to discard it and run the turn again.
    """

    def __init__(self, partial_content: str, cause: Exception) -> None:
        super().__init__(f"Stream interrupted after {len(partial_content)} chars: {cause}")
        self.partial_content = partial_content
        self.cause = cause


def _is_retryable(exc: Exception) -> bool:
    """Network errors, timeouts, 429 and 5xx are retried; other HTTP errors are not."""
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    if isinstance(exc, ResponseError):
        return exc.code in _RETRYABLE_CODES
    return isinstance(exc, (httpx.NetworkError, httpx.TimeoutException, httpx.RemoteProtocolError))


def _retry_delay(attempt: int, exc: Exception) -> float:
    """Exponential backoff. 429 honours ``Retry-After`` and otherwise backs off harder."""
    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429:
        retry_after = _parse_retry_after(exc.response.headers.get("retry-after"))
        return retry_after if retry_after is not None else float(5 * 2**attempt)
    return float(2**attempt)


def resolve_api_key(api_key: Optional[str], env_vars: Sequence[str], provider: str) -> str:
    """Return *api_key*, or the first of *env_vars* that is set, raising a clear error when neither is."""
    if api_key:
        return api_key
    for var in env_vars:
        value = os.environ.get(var)
        if value:
            return value
    raise ValueError(
        f"No API key for {provider}. Pass api_key=... or set the {' or '.join(env_vars)} environment variable."
    )


async def _post_json_with_retry(
    client: AsyncClient,
    url: str,
    headers: Dict[str, str],
    payload: Dict[str, Any],
    max_retries: int,
) -> Any:
    """POST *payload* and return the JSON body, with exponential backoff on network errors, 429 and 5xx."""
    attempts = max(1, max_retries)
    for attempt in range(attempts):
        try:
            response = await client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            return response.json()
        except _TRANSPORT_ERRORS as e:
            if not _is_retryable(e) or attempt == attempts - 1:
                raise
            await asyncio.sleep(_retry_delay(attempt, e))
    raise AssertionError("unreachable")


def _usable_call(call: Dict[str, Any]) -> Dict[str, Any]:
    """*call*, without its arguments if the model wrote anything but a JSON object: APIs reject the history."""
    function = call["function"]
    try:
        if isinstance(json.loads(function["arguments"] or "{}"), dict):
            return call
    except json.JSONDecodeError:
        pass
    return {**call, "function": {**function, "arguments": "{}"}}


class ToolLoopLimitError(RuntimeError):
    """The model kept requesting tool calls past ``max_tool_rounds``."""


class TurnResult(BaseModel):
    """Single-turn LLM response. Tool calls are in OpenAI format (not executed).

    To let the model continue from its own reasoning, put ``reasoning`` unchanged on the
    assistant message under the same key. It is only sent back to the endpoint and model
    it came from. Its ``data`` is whatever that API wants back, not text for display.
    """

    content: str
    tool_calls: List[Dict[str, Any]]
    finish_reason: str
    usage: Dict[str, int]
    reasoning: Optional[Dict[str, Any]] = None


class ProviderInfo:
    """Provider-level operations such as listing models. Not a pipeline node."""

    def __init__(
        self,
        name: str,
        api_key: str,
        base_url: str,
    ):
        self.name = name
        self.api_key = api_key
        self.base_url = base_url

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}')"

    async def models(self) -> List[str]:
        async with AsyncClient() as client:
            response = await client.get(
                f"{self.base_url}/models",
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=30.0,
            )
            response.raise_for_status()
            res = response.json()
            return [item["id"] for item in res.get("data", [])]


class ProviderText(BaseNode):
    """Chat completion node for any OpenAI-compatible ``/chat/completions`` endpoint.

    As a node it runs the full tool loop: tool calls are executed and fed back
    until the model returns a final answer. Use :meth:`call_once` to drive the
    loop yourself.

    The tool loop stops with :class:`ToolLoopLimitError` after ``max_tool_rounds``
    rounds of tool calls, so a model that never stops calling tools cannot run forever.

    Context:
        reads: ``messages`` (List[dict]), ``tools`` (List[Tool], optional),
            ``on_chunk`` (callable, optional; receives each text chunk when ``stream=True``)
        writes: ``messages`` (conversation including tool-call turns),
            ``assistant_message`` (str), ``openai_response`` (raw response, non-stream),
            ``parsed_response`` / ``parse_error`` (when ``response_format`` is ``json_object``)
    """

    _max_tokens_field = "max_tokens"
    """Request field that carries ``max_tokens``; subclasses override it when the API names it differently."""

    def __init__(
        self,
        name: str,
        api_key: Optional[str],
        base_url: str,
        model: str,
        temperature: Optional[float],
        max_tokens: Optional[int] = None,
        stream: bool = False,
        response_format: Optional[Dict[str, Any]] = None,
        max_retries: int = 3,
        timeout: Union[float, httpx.Timeout] = TEXT_TIMEOUT,
        max_tool_rounds: int = 10,
    ):
        super().__init__(name)
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.stream = stream
        self.base_url = base_url
        self.response_format = response_format
        self.max_retries = max_retries
        self.timeout = timeout
        self.max_tool_rounds = max_tool_rounds

    def _extra_payload(self) -> Dict[str, Any]:
        """Subclasses override to inject provider-specific payload fields (e.g. thinking, reasoning_effort)."""
        return {}

    async def exec(self, context: Dict[str, Any]) -> Any:
        messages = context.get("messages", [])
        tools: List[Tool] = context.get("tools", [])

        if not messages:
            raise ValueError("'messages' is required in context")

        messages = list(messages)
        headers = self._headers()
        on_chunk = context.get("on_chunk")
        tool_rounds = 0

        async with AsyncClient(timeout=self.timeout) as client:
            while True:
                payload = self._build_payload(messages, tools)
                message, finish_reason, _, data = await self._one_turn(client, headers, payload, on_chunk)
                # Non-stream asks again even when the model named no tool; stream takes that as the final answer
                has_calls = message.get("tool_calls") or not payload["stream"]
                # pause_turn: Claude stopped between its own server tools and goes on when sent its message back
                if finish_reason != "pause_turn" and not (finish_reason == "tool_calls" and tools and has_calls):
                    break
                tool_rounds += 1
                if tool_rounds > self.max_tool_rounds:
                    raise ToolLoopLimitError(
                        f"{self.name}: model still requested tools after {self.max_tool_rounds} rounds; "
                        "raise max_tool_rounds or check the tools' results."
                    )
                messages.append(message)
                messages.extend(await run_tool_calls(message.get("tool_calls", []), tools))

        context["messages"] = messages
        if payload["stream"]:
            context["assistant_message"] = message["content"] or ""
            return context["assistant_message"]

        content = message.get("content", "")
        context["openai_response"] = data
        context["assistant_message"] = content
        if self.response_format and self.response_format.get("type") == "json_object":
            try:
                context["parsed_response"] = json.loads(content)
                return context["parsed_response"]
            except json.JSONDecodeError:
                context["parse_error"] = "Failed to parse JSON response"
        return content

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _build_payload(self, messages: List[Dict[str, Any]], tools: Optional[List[Tool]]) -> Dict[str, Any]:
        """Request body shared by :meth:`exec` and :meth:`call_once`.

        ``temperature`` is omitted when None so the provider default applies. ``reasoning``
        on a message becomes ``reasoning_content`` for the endpoint and model that produced
        it, and is dropped for any other.
        """
        payload: Dict[str, Any] = {"model": self.model}
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.max_tokens:
            payload[self._max_tokens_field] = self.max_tokens
        if self.response_format:
            payload["response_format"] = self.response_format
        if tools:
            payload["tools"] = [t.to_dict() for t in tools]
            payload["tool_choice"] = "auto"
        payload.update(self._extra_payload())
        payload["messages"] = []
        for message in messages:
            reasoning = message.get("reasoning")
            message = {k: v for k, v in message.items() if k != "reasoning"}
            # A plain string is the field some APIs use themselves, not ours
            if isinstance(reasoning, dict) and reasoning["source"] == [self.base_url, payload["model"]]:
                message["reasoning_content"] = reasoning["data"]
            if message.get("tool_calls"):
                message["tool_calls"] = [_usable_call(call) for call in message["tool_calls"]]
            payload["messages"].append(message)
        payload["stream"] = self.stream
        if self.stream:
            payload["stream_options"] = {"include_usage": True}
        return payload

    async def _one_turn(
        self,
        client: AsyncClient,
        headers: Dict[str, str],
        payload: Dict[str, Any],
        on_chunk: Optional[Any],
    ) -> Tuple[Dict[str, Any], Optional[str], Dict[str, int], Any]:
        """Send one request and return (message, finish_reason, usage, raw response).

        *message* is an OpenAI-format assistant message, with ``reasoning_content`` replaced
        by ``reasoning`` tagged with its source. Streaming has no raw response.
        """
        if payload["stream"]:
            data = None
            message, finish_reason, usage = await self._stream_with_retry(client, headers, payload, on_chunk)
        else:
            data = await _post_json_with_retry(client, self.base_url, headers, payload, self.max_retries)
            message, finish_reason, usage = self._parse_response(data)

        message = dict(message)  # the raw response stays as received
        message.pop("reasoning", None)  # some APIs use this name for plain text
        reasoning = message.pop("reasoning_content", None)
        if reasoning is not None:
            message["reasoning"] = {"source": [self.base_url, payload["model"]], "data": reasoning}
        return message, finish_reason, usage, data

    def _parse_response(self, data: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[str], Dict[str, int]]:
        """Read (message, finish_reason, usage) from a non-stream response."""
        if not data.get("choices"):
            raise ValueError(f"API returned no choices: {data}")
        choice = data["choices"][0]
        return choice["message"], choice.get("finish_reason"), self._parse_usage(data.get("usage"))

    def _parse_usage(self, raw: Optional[Dict[str, Any]]) -> Dict[str, int]:
        """Token counts from the API's ``usage`` object; 0 for whatever it does not provide."""
        raw = raw or {}
        return {
            "input": raw.get("prompt_tokens") or 0,
            "output": raw.get("completion_tokens") or 0,
            "total": raw.get("total_tokens") or 0,
            "cached": (raw.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
            "reasoning": (raw.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0,
        }

    async def _stream_with_retry(
        self,
        client: AsyncClient,
        headers: Dict[str, str],
        payload: Dict[str, Any],
        on_chunk: Optional[Any],
    ) -> Tuple[Dict[str, Any], Optional[str], Dict[str, int]]:
        """Stream one turn through :meth:`_parse_stream`, retrying network errors, 429 and 5xx.

        Retries only while nothing has been passed to ``on_chunk``; a failure after that
        raises :class:`StreamInterruptedError` instead.
        """
        sent = ""

        async def emit(chunk: str) -> None:
            nonlocal sent
            if on_chunk is None:
                return
            sent += chunk
            if inspect.iscoroutinefunction(on_chunk):
                await on_chunk(chunk)
            else:
                on_chunk(chunk)

        attempts = max(1, self.max_retries)
        for attempt in range(attempts):
            try:
                async with client.stream("POST", self.base_url, headers=headers, json=payload) as response:
                    if 400 <= response.status_code < 500:
                        body = await response.aread()
                        # TODO: Replace with a custom error
                        text = body.decode(errors="replace")
                        logger.error("HTTP %s from %s: %s", response.status_code, self.base_url, text)
                    if response.status_code >= 400:
                        response.raise_for_status()
                    return await self._parse_stream(response.aiter_lines(), emit)
            except _TRANSPORT_ERRORS as e:
                if sent:
                    raise StreamInterruptedError(sent, e) from e
                if not _is_retryable(e) or attempt == attempts - 1:
                    raise
                await asyncio.sleep(_retry_delay(attempt, e))

        raise AssertionError("unreachable")

    async def _parse_stream(  # noqa: C901
        self,
        lines: AsyncIterator[str],
        emit: Callable[[str], Awaitable[None]],
    ) -> Tuple[Dict[str, Any], Optional[str], Dict[str, int]]:
        """Read (message, finish_reason, usage) from the SSE *lines*, passing each text chunk to *emit*."""
        content = ""
        reasoning = None
        data = choice = None
        tool_calls: Dict[int, Dict[str, Any]] = {}
        finish_reason = None
        usage = None
        done_received = False

        async for line in lines:
            if not line.startswith("data: "):
                continue

            data_str = line[6:]
            if data_str == "[DONE]":
                done_received = True
                break

            try:
                data = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            usage = data.get("usage") or usage
            if not data.get("choices"):
                continue

            choice = data["choices"][0]
            delta = choice.get("delta") or {}
            finish_reason = choice.get("finish_reason") or finish_reason

            if delta.get("reasoning_content") is not None:
                reasoning = (reasoning or "") + delta["reasoning_content"]

            if delta.get("content"):
                content += delta["content"]
                await emit(delta["content"])

            for fragment in delta.get("tool_calls") or []:
                call = tool_calls.setdefault(
                    fragment.get("index", 0),
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                )
                call["id"] += fragment.get("id") or ""
                for key in ("name", "arguments"):
                    call["function"][key] += (fragment.get("function") or {}).get(key) or ""
                if "extra_content" in fragment:  # Gemini's thought signature
                    call["extra_content"] = fragment["extra_content"]

        if choice is None:
            raise ValueError(f"API returned no choices: {data}")
        if not done_received and not tool_calls:
            warnings.warn("Stream ended before [DONE] was received; response may be incomplete.", stacklevel=2)

        message = {
            "role": "assistant",
            "content": content or None,
            "tool_calls": [tool_calls[i] for i in sorted(tool_calls)],
        }
        if reasoning is not None:
            message["reasoning_content"] = reasoning
        return message, finish_reason, self._parse_usage(usage)

    async def call_once(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Tool]] = None,
        system_prompt: Optional[str] = None,
        on_chunk: Optional[Any] = None,
    ) -> TurnResult:
        """Single LLM API call — no tool execution.

        Prepends system_prompt as a system message if provided.
        Returns TurnResult with tool_calls in normalized OpenAI format.
        The Agent drives the tool loop; this method only covers one turn.
        Use :func:`hai.tool.run_tool_calls` to execute the returned tool calls.
        """
        full_messages: List[Dict[str, Any]] = []
        if system_prompt:
            full_messages.append({"role": "system", "content": system_prompt})
        full_messages.extend(messages)

        payload = self._build_payload(full_messages, tools)
        async with AsyncClient(timeout=self.timeout) as client:
            message, finish_reason, usage, _ = await self._one_turn(client, self._headers(), payload, on_chunk)

        return TurnResult(
            content=message.get("content") or "",
            tool_calls=message.get("tool_calls") or [],
            finish_reason=finish_reason or "",
            usage=usage,
            reasoning=message.get("reasoning"),
        )


class ProviderSTT(BaseNode):
    """Speech-to-text node for OpenAI-compatible ``/audio/transcriptions`` endpoints.

    Context:
        reads: ``audio`` (bytes), ``format`` (str, default ``"webm"``), ``language`` (str, optional)
        writes: ``transcript`` (str)
    """

    def __init__(
        self,
        name: str,
        api_key: str,
        base_url: str,
        model: str = "whisper-1",
        language: Optional[str] = None,
        temperature: float = 0.0,
        timeout: float = 60.0,
    ) -> None:
        super().__init__(name)
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.language = language
        self.temperature = temperature
        self.timeout = timeout

    async def exec(self, context: Dict[str, Any]) -> Any:
        audio: bytes = context["audio"]
        fmt: str = context.get("format", "webm")
        language: Optional[str] = context.get("language", self.language)
        transcript = await self.transcribe(audio, fmt, language)
        context["transcript"] = transcript
        return transcript

    async def transcribe(
        self,
        audio: bytes,
        format: str = "webm",
        language: Optional[str] = None,
    ) -> str:
        """Convert audio bytes to text."""
        headers = {"Authorization": f"Bearer {self.api_key}"}
        files = {"file": (f"audio.{format}", audio, f"audio/{format}")}
        data: Dict[str, Any] = {
            "model": self.model,
            "response_format": "text",
            "temperature": str(self.temperature),
        }
        if language or self.language:
            data["language"] = language or self.language

        async with AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                self.base_url,
                headers=headers,
                files=files,
                data=data,
            )
            response.raise_for_status()
            return response.text.strip()


class ProviderTTS(BaseNode):
    """Base class for text-to-speech nodes.

    Subclasses implement :meth:`synthesize` and :meth:`synthesize_stream` with their
    own provider-specific options; the node behaviour is shared.

    Context:
        reads: ``speech_text`` (str)
        writes: ``speech_audio`` (bytes)
    """

    def __init__(self, name: str, base_url: str, timeout: float = 60.0) -> None:
        super().__init__(name)
        self.base_url = base_url
        self.timeout = timeout

    async def exec(self, context: Dict[str, Any]) -> Any:
        audio = await self.synthesize(context["speech_text"])
        context["speech_audio"] = audio
        return audio

    @abstractmethod
    async def synthesize(self, text: str) -> bytes:
        """Convert text to complete audio bytes."""

    @abstractmethod
    def synthesize_stream(self, text: str, chunk_size: int = 4096) -> AsyncIterator[bytes]:
        """Yield audio bytes in chunks as they are produced."""


class ProviderEmbedding(BaseNode):
    """Embedding node for OpenAI-compatible ``/embeddings`` endpoints.

    Context:
        reads: ``input`` (str or List[str])
        writes: ``embeddings`` (List[List[float]], one per input; a single str gives a
            one-element list), ``response`` (raw API response)
    """

    def __init__(
        self,
        name: str,
        api_key: str,
        base_url: str,
        model: str,
        max_retries: int = 3,
        timeout: float = 30.0,
    ):
        super().__init__(name)
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.max_retries = max_retries
        self.timeout = timeout

    async def exec(self, context: Dict[str, Any]) -> Any:
        input_text = context.get("input")

        if not input_text:
            raise ValueError("'input' is required in context for embedding generation")

        payload = {
            "model": self.model,
            "input": input_text,
        }

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        async with AsyncClient(timeout=self.timeout) as client:
            data = await _post_json_with_retry(client, self.base_url, headers, payload, self.max_retries)

        embeddings = [item["embedding"] for item in sorted(data["data"], key=lambda item: item.get("index", 0))]
        context["embeddings"] = embeddings
        context["response"] = data
        return embeddings
