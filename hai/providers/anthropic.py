import json
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, List, Optional, Tuple, Union

import httpx
from httpx import AsyncClient

from hai.tool import Tool

from .providers import TEXT_TIMEOUT, ProviderInfo, ProviderText, ResponseError, resolve_api_key

_API_KEY_ENV = ("ANTHROPIC_API_KEY",)
# Later versions reject temperature on every model, this one leaves it to the model
_ANTHROPIC_VERSION = "2023-06-01"
# The API requires a limit. This is the highest that every current model accepts.
_DEFAULT_MAX_TOKENS = 64000

_FINISH_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "tool_use": "tool_calls",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "refusal": "content_filter",
}


def _to_blocks(content: Any) -> List[Dict[str, Any]]:
    """Convert Chat message content. Parts that are not Chat text or images are passed on as they are."""
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    blocks = []
    for part in content or []:
        if part["type"] == "image_url":
            url = part["image_url"]["url"]
            if url.startswith("data:"):
                header, data = url[len("data:") :].split(",", 1)
                source = {"type": "base64", "media_type": header.split(";")[0], "data": data}
            else:
                source = {"type": "url", "url": url}
            part = {"type": "image", "source": source}
        if part.get("text") != "":  # the API rejects empty text
            blocks.append(part)
    return blocks


def _read_blocks(blocks: List[Dict[str, Any]]) -> Tuple[str, List[Dict[str, Any]]]:
    """Text and Chat-format tool calls of a response's content blocks."""
    content = ""
    tool_calls = []
    for block in blocks:
        if block["type"] == "text":
            content += block["text"]
        elif block["type"] == "tool_use":
            arguments = block["input"]
            if not isinstance(arguments, str):  # a string is JSON that was cut off
                arguments = json.dumps(arguments, ensure_ascii=False)
            function = {"name": block["name"], "arguments": arguments}
            tool_calls.append({"id": block["id"], "type": "function", "function": function})
    return content, tool_calls


def _to_messages(messages: List[Dict[str, Any]]) -> Tuple[str, List[Dict[str, Any]]]:
    """Convert Chat messages to (system prompt, messages), joining consecutive messages of one role.

    That puts the results of parallel tool calls into a single user message, as the API
    asks for, with the images that follow them.
    """
    system = []
    converted: List[Dict[str, Any]] = []
    for message in messages:
        role = message["role"]
        content = message.get("content")
        blocks = _to_blocks(content)
        if role == "system":
            system.extend(block["text"] for block in blocks)
            continue
        if role == "tool":
            role = "user"
            result = content if isinstance(content, str) else blocks
            blocks = [{"type": "tool_result", "tool_use_id": message["tool_call_id"], "content": result}]
        elif role == "assistant":
            tool_calls = message.get("tool_calls") or []
            received = message.get("reasoning_content")  # a string is raw reasoning of another API
            if isinstance(received, list) and _read_blocks(received) == (_read_blocks(blocks)[0], tool_calls):
                blocks = received
            else:
                for call in tool_calls:
                    function = call["function"]
                    arguments = json.loads(function["arguments"] or "{}")
                    blocks.append({"type": "tool_use", "id": call["id"], "name": function["name"], "input": arguments})
        if converted and converted[-1]["role"] == role:
            converted[-1]["content"].extend(blocks)
        elif blocks:
            converted.append({"role": role, "content": list(blocks)})
    return "\n\n".join(system), converted


def _to_tool(function: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "name": function["name"],
        "description": function["description"],
        "input_schema": function["parameters"],
    }


class Anthropic(ProviderInfo):
    def __init__(
        self,
        name: str = "Anthropic",
        api_key: Optional[str] = None,
        base_url: str = "https://api.anthropic.com/v1",
    ):
        super().__init__(
            name=name,
            api_key=resolve_api_key(api_key, _API_KEY_ENV, "Anthropic"),
            base_url=base_url,
        )

    async def models(self) -> List[str]:
        """Model ids from Anthropic's native ``/models`` endpoint. Follows every result page."""
        headers = {"x-api-key": self.api_key, "anthropic-version": _ANTHROPIC_VERSION}
        params: Dict[str, Any] = {"limit": 1000}
        ids: List[str] = []
        async with AsyncClient(timeout=30.0) as client:
            while True:
                response = await client.get(f"{self.base_url}/models", headers=headers, params=params)
                response.raise_for_status()
                res = response.json()
                ids.extend(item["id"] for item in res.get("data", []))
                if not res.get("has_more") or not res.get("last_id"):
                    return ids
                params["after_id"] = res["last_id"]


class AnthropicText(ProviderText):
    """Claude through the Messages API (``/v1/messages``).

    Only the wire format differs: messages, tools, ``response_format`` and results stay in
    Chat Completions format. ``reasoning`` holds the content blocks as received, thinking
    included, and they are sent back in place of the message. A message whose text or tool
    calls were edited since is sent without them.

    ``reasoning_effort`` is passed on as ``output_config.effort`` and ``temperature`` is sent
    only when given; which values are accepted depends on the model. Thinking tokens count
    against ``max_tokens``, which is 64000 when not given. The prompt is cached automatically.
    ``extra_params`` are Messages API fields.
    """

    def __init__(
        self,
        name: str = "Anthropic",
        api_key: Optional[str] = None,
        model: str = "claude-sonnet-5-6",
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stream: bool = False,
        max_retries: int = 3,
        timeout: Union[float, httpx.Timeout] = TEXT_TIMEOUT,
        max_tool_rounds: int = 10,
        base_url: str = "https://api.anthropic.com/v1/messages",
        reasoning_effort: Optional[str] = None,
        extra_params: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            name=name,
            api_key=resolve_api_key(api_key, _API_KEY_ENV, "Anthropic"),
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

    def _headers(self) -> Dict[str, str]:
        return {
            "x-api-key": self.api_key,
            "anthropic-version": _ANTHROPIC_VERSION,
            "anthropic-beta": "thinking-binding-controls-2026-08-01",  # for block_binding below
        }

    def _extra_payload(self) -> Dict[str, Any]:
        return {"cache_control": {"type": "ephemeral"}, **self.extra_params}

    def _build_payload(self, messages: List[Dict[str, Any]], tools: Optional[List[Tool]]) -> Dict[str, Any]:
        """The Chat request body of the base class, converted."""
        payload = super()._build_payload(messages, tools)
        payload.setdefault("max_tokens", _DEFAULT_MAX_TOKENS)
        payload.pop("stream_options", None)

        system, payload["messages"] = _to_messages(payload["messages"])
        if system:
            payload["system"] = system
        # Thinking is only valid after exactly the messages it was written for, and some models answer
        # 400 otherwise. Callers may shorten or join messages, so let the API drop what no longer fits.
        thinking = payload.get("thinking", {"type": "adaptive"})
        sent = {block["type"] for message in payload["messages"] for block in message["content"]}
        if sent & {"thinking", "redacted_thinking"} and thinking["type"] in ("adaptive", "enabled"):
            payload["thinking"] = {"block_binding": {"prefix_mismatch_behavior": "drop_block"}, **thinking}

        if "tools" in payload:
            # Tools given through extra_params are already in Messages format
            payload["tools"] = [_to_tool(tool["function"]) if "function" in tool else tool for tool in payload["tools"]]
        if payload.get("tool_choice") == "auto":  # the default
            del payload["tool_choice"]

        output_config = dict(payload.get("output_config", {}))
        if self.reasoning_effort is not None:
            output_config["effort"] = self.reasoning_effort
        response_format = payload.pop("response_format", None)
        if response_format:
            if response_format["type"] != "json_schema":
                raise ValueError(f"Claude has no response_format {response_format['type']!r}, use 'json_schema'.")
            output_config["format"] = {"type": "json_schema", "schema": response_format["json_schema"]["schema"]}
        if output_config:
            payload["output_config"] = output_config
        return payload

    def _parse_response(self, data: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[str], Dict[str, int]]:
        stop_reason = data["stop_reason"]
        if stop_reason == "schema_enforcement_failed":
            raise ResponseError(stop_reason, "The output does not match the schema and must be discarded.")

        blocks = data["content"]
        content, tool_calls = _read_blocks(blocks)
        if stop_reason != "tool_use":
            # Calls of a cut off response are not run, and a call without its result is rejected
            blocks = [block for block in blocks if block["type"] != "tool_use"]
        message = {
            "role": "assistant",
            "content": content,
            "tool_calls": tool_calls,
            "reasoning_content": blocks,
        }
        return message, _FINISH_REASONS.get(stop_reason, stop_reason), self._parse_usage(data["usage"])

    def _parse_usage(self, raw: Optional[Dict[str, Any]]) -> Dict[str, int]:
        raw = raw or {}
        cached = raw.get("cache_read_input_tokens") or 0
        # input_tokens leaves out what was read from or written to the cache
        full_input = (raw.get("input_tokens") or 0) + cached + (raw.get("cache_creation_input_tokens") or 0)
        output = raw.get("output_tokens") or 0
        return {
            "input": full_input,
            "output": output,
            "total": full_input + output,
            "cached": cached,
            "reasoning": (raw.get("output_tokens_details") or {}).get("thinking_tokens") or 0,
        }

    async def _parse_stream(  # noqa: C901
        self,
        lines: AsyncIterator[str],
        emit: Callable[[str], Awaitable[None]],
    ) -> Tuple[Dict[str, Any], Optional[str], Dict[str, int]]:
        blocks: List[Dict[str, Any]] = []
        inputs: Dict[int, str] = {}
        usage: Dict[str, Any] = {}
        stop_reason = None
        async for line in lines:
            if not line.startswith("data: "):
                continue
            event = json.loads(line[6:])
            kind = event["type"]
            if kind == "message_start":
                usage = event["message"]["usage"]
            elif kind == "content_block_start":
                blocks.append(event["content_block"])
            elif kind == "content_block_delta":
                block = blocks[event["index"]]
                delta = event["delta"]
                if delta["type"] == "text_delta":
                    block["text"] += delta["text"]
                    await emit(delta["text"])
                elif delta["type"] == "thinking_delta":
                    block["thinking"] += delta["thinking"]
                elif delta["type"] == "signature_delta":
                    block["signature"] = delta["signature"]
                elif delta["type"] == "citations_delta":
                    block["citations"] = [*(block.get("citations") or []), delta["citation"]]
                elif delta["type"] == "input_json_delta":
                    inputs[event["index"]] = inputs.get(event["index"], "") + delta["partial_json"]
            elif kind == "message_delta":
                stop_reason = event["delta"].get("stop_reason") or stop_reason
                usage.update({key: value for key, value in event["usage"].items() if value is not None})
            elif kind == "message_stop":
                for index, value in inputs.items():
                    try:
                        blocks[index]["input"] = json.loads(value or "{}")
                    except json.JSONDecodeError:  # cut off
                        blocks[index]["input"] = value
                return self._parse_response({"content": blocks, "stop_reason": stop_reason, "usage": usage})
            elif kind == "error":
                raise ResponseError(event["error"]["type"], event["error"]["message"])
        raise httpx.RemoteProtocolError("Stream ended before the response was complete.")
