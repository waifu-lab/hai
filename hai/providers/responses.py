import json
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, List, Optional, Tuple

import httpx

from hai.tool import Tool

from .providers import ProviderText, ResponseError


def _to_content(content: Any) -> Any:
    """Convert Chat message content; a plain string is valid in both APIs."""
    if isinstance(content, str):
        return content
    parts = []
    for part in content:
        if part["type"] == "text":
            part = {"type": "input_text", "text": part["text"]}
        elif part["type"] == "image_url":
            image = part["image_url"]
            part = {"type": "input_image", "image_url": image["url"], "detail": image.get("detail", "auto")}
        elif part["type"] == "file":
            part = {"type": "input_file", **part["file"]}
        parts.append(part)
    return parts


def _read_output(output: List[Dict[str, Any]]) -> Tuple[str, List[Dict[str, Any]]]:
    """Text and Chat-format tool calls of a response's output items."""
    content = ""
    tool_calls = []
    for item in output:
        if item["type"] == "message":
            # A refusal is what the model answered, so it is returned as the text
            content += "".join(part.get("text") or part.get("refusal") or "" for part in item["content"])
        elif item["type"] == "function_call":
            function = {"name": item["name"], "arguments": item["arguments"]}
            tool_calls.append({"id": item["call_id"], "type": "function", "function": function})
    return content, tool_calls


def _to_input(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert Chat messages to Responses input items."""
    items: List[Dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        if message["role"] == "tool":
            output = _to_content(content)
            items.append({"type": "function_call_output", "call_id": message["tool_call_id"], "output": output})
        elif message["role"] == "assistant":
            if isinstance(content, list):
                content = "".join(part.get("text", "") for part in content)
            tool_calls = message.get("tool_calls") or []
            output = message.get("reasoning_content")  # a string is raw reasoning of another API
            if isinstance(output, list) and _read_output(output) == (content or "", tool_calls):
                items.extend(output)
                continue
            if content:
                items.append({"role": "assistant", "content": content})
            for call in tool_calls:
                items.append({"type": "function_call", "call_id": call["id"], **call["function"]})
        else:
            items.append({"role": message["role"], "content": _to_content(content)})
    return items


class ResponsesText(ProviderText):
    """:class:`ProviderText` speaking the OpenAI Responses API (``/v1/responses``).

    Only the wire format differs: messages, tools, ``response_format`` and results stay in
    Chat Completions format. Nothing is stored by OpenAI. ``reasoning`` holds the output
    items as received, encrypted reasoning included, and they are sent back in place of
    the message. A message whose text or tool calls were edited since is sent without them.
    """

    _max_tokens_field = "max_output_tokens"

    def _build_payload(self, messages: List[Dict[str, Any]], tools: Optional[List[Tool]]) -> Dict[str, Any]:
        """The Chat request body of the base class, converted."""
        payload = super()._build_payload(messages, tools)
        payload["input"] = _to_input(payload.pop("messages"))
        payload["store"] = False
        payload.pop("stream_options", None)
        if "tools" in payload:
            # Responses turns strict mode on unless told otherwise, which would make optional parameters required.
            # Built-in tools given through extra_params are already in Responses format.
            payload["tools"] = [
                {"type": "function", "strict": False, **tool["function"]} if "function" in tool else tool
                for tool in payload["tools"]
            ]
        choice = payload.get("tool_choice")
        if isinstance(choice, dict) and "function" in choice:
            payload["tool_choice"] = {"type": "function", **choice["function"]}
        if "response_format" in payload:
            chosen = payload.pop("response_format")
            text_format = {"type": chosen["type"], **chosen.get("json_schema", {})}
            payload["text"] = {**payload.get("text", {}), "format": text_format}
        return payload

    def _parse_response(self, data: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[str], Dict[str, int]]:
        if data.get("error"):
            raise ResponseError(data["error"]["code"], data["error"]["message"])

        output = data["output"]
        content, tool_calls = _read_output(output)
        if data["status"] == "incomplete":
            # Calls of a cut off response are not run, and a call without its result is rejected
            output = [item for item in output if item["type"] != "function_call"]
            reason = data["incomplete_details"]["reason"]
            finish_reason = "length" if reason == "max_output_tokens" else reason
        else:
            finish_reason = "tool_calls" if tool_calls else "stop"

        message = {
            "role": "assistant",
            "content": content,
            "tool_calls": tool_calls,
            "reasoning_content": output,
        }
        return message, finish_reason, self._parse_usage(data.get("usage"))

    def _parse_usage(self, raw: Optional[Dict[str, Any]]) -> Dict[str, int]:
        raw = raw or {}
        return {
            "input": raw.get("input_tokens") or 0,
            "output": raw.get("output_tokens") or 0,
            "total": raw.get("total_tokens") or 0,
            "cached": (raw.get("input_tokens_details") or {}).get("cached_tokens") or 0,
            "reasoning": (raw.get("output_tokens_details") or {}).get("reasoning_tokens") or 0,
        }

    async def _parse_stream(
        self,
        lines: AsyncIterator[str],
        emit: Callable[[str], Awaitable[None]],
    ) -> Tuple[Dict[str, Any], Optional[str], Dict[str, int]]:
        content = ""
        output = []
        async for line in lines:
            if not line.startswith("data: "):
                continue
            event = json.loads(line[6:])
            kind = event["type"]
            if kind in ("response.output_text.delta", "response.refusal.delta"):
                content += event["delta"]
                await emit(event["delta"])
            elif kind == "response.output_item.done":
                output.append(event["item"])
            elif kind in ("response.completed", "response.incomplete", "response.failed"):
                message, finish_reason, usage = self._parse_response({**event["response"], "output": output})
                message["content"] = content  # an item cut off half-way may never be reported as done
                return message, finish_reason, usage
            elif kind == "error":
                raise ResponseError(event["code"], event["message"])
        raise httpx.RemoteProtocolError("Stream ended before the response was complete.")
