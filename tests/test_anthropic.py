import asyncio
import json

import httpx
import pytest

from hai.providers import (
    AnthropicText,
    ResponseError,
    StreamInterruptedError,
    ToolLoopLimitError,
    create_text_provider,
)
from hai.tool import ImageResult, Tool

URL = "https://api.anthropic.com/v1/messages"
HI = [{"role": "user", "content": "hi"}]
PARAMETERS = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}
ECHO = Tool(name="echo", description="Echo.", parameters=PARAMETERS, func=lambda text: text)
DROP = {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}}
USAGE = {
    "input_tokens": 50,
    "cache_read_input_tokens": 1000,
    "cache_creation_input_tokens": 200,
    "output_tokens": 30,
    "output_tokens_details": {"thinking_tokens": 20},
}


def thinking(n):
    """The text is empty by default on current models, the signature holds the reasoning."""
    return {"type": "thinking", "thinking": "", "signature": f"EqQB{n}"}


def text(value):
    return {"type": "text", "text": value}


def call(n):
    return {"type": "tool_use", "id": f"toolu_{n}", "name": "echo", "input": {"text": f"t{n}"}}


def result(n):
    return {"type": "tool_result", "tool_use_id": f"toolu_{n}", "content": f"t{n}"}


def user(*blocks):
    return {"role": "user", "content": list(blocks)}


def assistant(*blocks):
    return {"role": "assistant", "content": list(blocks)}


def chat_call(n):
    return {"id": f"toolu_{n}", "type": "function", "function": {"name": "echo", "arguments": f'{{"text": "t{n}"}}'}}


def sse(*events, error=None):
    async def stream():
        for event in events:
            yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()
        if error:
            raise error

    return httpx.Response(200, content=stream())


def start(usage=USAGE):
    message = {"id": "msg_1", "type": "message", "role": "assistant", "content": [], "stop_reason": None}
    return {"type": "message_start", "message": {**message, "usage": {**usage, "output_tokens": 1}}}


def block_events(index, block):
    def delta(**value):
        return {"type": "content_block_delta", "index": index, "delta": value}

    empty = {"text": {"text": ""}, "thinking": {"thinking": "", "signature": ""}, "tool_use": {"input": {}}}
    yield {"type": "content_block_start", "index": index, "content_block": {**block, **empty.get(block["type"], {})}}
    if block["type"] == "text":
        half = len(block["text"]) // 2
        yield delta(type="text_delta", text=block["text"][:half])
        yield {"type": "ping"}
        yield delta(type="text_delta", text=block["text"][half:])
    elif block["type"] == "thinking":
        yield delta(type="thinking_delta", thinking=block["thinking"])
        yield delta(type="signature_delta", signature=block["signature"])
    elif block["type"] == "tool_use":
        raw = block["input"] if isinstance(block["input"], str) else json.dumps(block["input"])
        for part in ("", raw[:5], raw[5:]):
            yield delta(type="input_json_delta", partial_json=part)
    yield {"type": "content_block_stop", "index": index}


def events(*blocks, stop="end_turn"):
    yield start()
    for index, block in enumerate(blocks):
        yield from block_events(index, block)
    usage = {k: USAGE[k] for k in ("output_tokens", "output_tokens_details")}
    yield {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None}, "usage": usage}
    yield {"type": "message_stop"}


def reply(stream, *blocks, stop="end_turn"):
    if stream:
        return sse(*events(*blocks, stop=stop))
    return httpx.Response(200, json={"id": "msg_1", "content": list(blocks), "stop_reason": stop, "usage": USAGE})


def replies(mock_http, *responses):
    remaining = iter(responses)
    mock_http.handler = lambda _req: next(remaining)


def claude(model="claude-opus-5-6", **options):
    return AnthropicText(api_key="k", model=model, **options)


def call_once(llm, messages=HI, **options):
    return asyncio.run(llm.call_once(messages, **options))


def run_exec(llm, messages=HI, **context):
    context = {"messages": messages, **context}
    return asyncio.run(llm.exec(context)), context


both = pytest.mark.parametrize("stream", [False, True])


@both
def test_two_tool_rounds_with_thinking(mock_http, stream):
    redacted = {"type": "redacted_thinking", "data": "EmwK"}
    round_1 = [thinking(1), redacted, text("Let me check."), call(1)]
    round_2 = [thinking(2), call(2), call(3)]
    replies(
        mock_http,
        reply(stream, *round_1, stop="tool_use"),
        reply(stream, *round_2, stop="tool_use"),
        reply(stream, thinking(3), text("done")),
    )
    chunks = []
    messages = [{"role": "system", "content": "sys"}, *HI]
    llm = claude(stream=stream, reasoning_effort="max", max_tokens=5000)
    answer, context = run_exec(llm, messages, tools=[ECHO], on_chunk=chunks.append)

    assert answer == context["assistant_message"] == "done"
    assert "".join(chunks) == ("Let me check.done" if stream else "")
    request = mock_http.requests[0]
    assert str(request.url) == URL
    assert request.headers["x-api-key"] == "k"
    assert request.headers["anthropic-version"] == "2023-06-01"
    assert "authorization" not in request.headers
    first, second, third = mock_http.bodies()
    assert first == {
        "model": "claude-opus-5-6",
        "system": "sys",
        "messages": [user(text("hi"))],
        "max_tokens": 5000,
        "output_config": {"effort": "max"},
        "cache_control": {"type": "ephemeral"},
        "tools": [{"name": "echo", "description": "Echo.", "input_schema": PARAMETERS}],
        "stream": stream,
    }
    history = [user(text("hi")), assistant(*round_1), user(result(1))]
    assert second == {**first, "thinking": DROP, "messages": history}
    history += [assistant(*round_2), user(result(2), result(3))]
    assert third == {**first, "thinking": DROP, "messages": history}
    # The conversation itself stays in Chat format
    roles = [m["role"] for m in context["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "tool", "tool"]
    assert context["messages"][2]["tool_calls"] == [chat_call(1)]


@both
def test_call_once_result(mock_http, stream):
    mock_http.handler = lambda _req: reply(stream, thinking(1), text("a"), text("b"), call(1), stop="tool_use")
    assert call_once(claude(stream=stream), tools=[ECHO]).model_dump() == {
        "content": "ab",
        "tool_calls": [chat_call(1)],
        "finish_reason": "tool_calls",
        "usage": {"input": 1250, "output": 30, "total": 1280, "cached": 1000, "reasoning": 20},
        "reasoning": {"source": [URL, "claude-opus-5-6"], "data": [thinking(1), text("a"), text("b"), call(1)]},
    }


def test_content_is_rebuilt_for_another_model_or_after_an_edit(mock_http):
    mock_http.handler = lambda _req: reply(False, thinking(1), text("a"), call(1), stop="tool_use")
    turn = call_once(claude(), tools=[ECHO])
    message = {"role": "assistant", "content": turn.content, "tool_calls": turn.tool_calls, "reasoning": turn.reasoning}
    message = json.loads(json.dumps(message))
    call_once(claude(), [message])
    call_once(claude("claude-sonnet-5-6"), [message])
    call_once(claude(), [{**message, "content": "[removed]"}])
    call_once(claude(), [{**message, "content": "", "tool_calls": None}, *HI])
    same, other, edited, emptied = mock_http.bodies()[1:]
    assert same["messages"] == [assistant(thinking(1), text("a"), call(1))]
    assert other["messages"] == [assistant(text("a"), call(1))]
    assert edited["messages"] == [assistant(text("[removed]"), call(1))]
    assert emptied["messages"] == [user(text("hi"))]
    assert "thinking" in same
    assert not any("thinking" in body for body in (other, edited, emptied))


def test_image_tool_results(mock_http):
    shot = Tool("echo", "", PARAMETERS, lambda text: ImageResult(text.encode(), "image/jpeg"))
    replies(mock_http, reply(False, call(1), call(2), stop="tool_use"), reply(False, text("done")))
    run_exec(claude(), tools=[shot])
    sent = mock_http.bodies()[1]["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "user"]
    kinds = [block["type"] for block in sent[2]["content"]]
    assert kinds == ["tool_result", "tool_result", "text", "image", "text", "image"]
    assert sent[2]["content"][3]["source"] == {"type": "base64", "media_type": "image/jpeg", "data": "dDE="}


def test_message_conversion(mock_http):
    mock_http.handler = lambda _req: reply(False, text("ok"))
    image = {"type": "image_url", "image_url": {"url": "https://x.example/a.png", "detail": "low"}}
    messages = [
        {"role": "system", "content": [{"type": "text", "text": "a"}]},
        {"role": "user", "content": [{"type": "text", "text": "look"}, image]},
        {"role": "system", "content": "b"},
        {"role": "assistant", "content": None, "tool_calls": [chat_call(1)], "reasoning_content": "of another API"},
        {"role": "tool", "tool_call_id": "toolu_1", "content": [{"type": "text", "text": "x"}]},
        {"role": "user", "content": "next"},
    ]
    before = json.dumps(messages)
    call_once(claude(), messages)
    body = mock_http.bodies()[0]
    assert body["system"] == "a\n\nb"
    assert body["messages"] == [
        user(text("look"), {"type": "image", "source": {"type": "url", "url": "https://x.example/a.png"}}),
        assistant(call(1)),
        user({**result(1), "content": [text("x")]}, text("next")),
    ]
    assert json.dumps(messages) == before


@both
def test_continued_after_truncation(mock_http, stream):
    """As Shuvi does it: leave out the calls, then join content and data of both parts."""
    cut = {**call(1), "input": '{"text": "t' if stream else {}}
    replies(
        mock_http,
        reply(stream, thinking(1), text("Hel"), cut, stop="max_tokens"),
        reply(stream, thinking(2), text("lo")),
        reply(stream, text("ok")),
    )
    llm = claude(stream=stream)
    first = call_once(llm, tools=[ECHO])
    assert (first.content, first.finish_reason, len(first.tool_calls)) == ("Hel", "length", 1)
    second = call_once(llm, [{"role": "assistant", "content": first.content, "reasoning": first.reasoning}, *HI])
    joined = {**second.reasoning, "data": first.reasoning["data"] + second.reasoning["data"]}
    call_once(llm, [{"role": "assistant", "content": first.content + second.content, "reasoning": joined}])
    _, continuing, after = mock_http.bodies()
    assert continuing["messages"] == [assistant(thinking(1), text("Hel")), user(text("hi"))]
    # thinking(2) followed the prompt that is gone now: the API would answer 400 without drop_block
    assert after["messages"] == [assistant(thinking(1), text("Hel"), thinking(2), text("lo"))]
    assert after["thinking"] == DROP
    assert "thinking-binding-controls-2026-08-01" in mock_http.requests[2].headers["anthropic-beta"]


@both
def test_truncated_tool_call_is_not_run(mock_http, stream):
    replies(mock_http, reply(stream, {**call(1), "input": '{"text": "t' if stream else {}}, stop="max_tokens"))
    answer, context = run_exec(claude(stream=stream), tools=[ECHO])
    assert answer == ""
    assert context["messages"] == HI


@both
@pytest.mark.parametrize(
    ("stop", "finish"),
    [
        ("end_turn", "stop"),
        ("stop_sequence", "stop"),
        ("max_tokens", "length"),
        ("model_context_window_exceeded", "length"),
        ("refusal", "content_filter"),
        ("pause_turn", "pause_turn"),
    ],
)
def test_finish_reason(mock_http, stream, stop, finish):
    mock_http.handler = lambda _req: reply(stream, text("ab"), stop=stop)
    turn = call_once(claude(stream=stream))
    assert (turn.content, turn.finish_reason) == ("ab", finish)


@both
def test_paused_turn_is_continued(mock_http, stream):
    search = {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "x"}}
    paused = [thinking(1), text("Searching"), search]
    replies(mock_http, reply(stream, *paused, stop="pause_turn"), reply(stream, text("found")))
    web_search = {"type": "web_search_20260318", "name": "web_search"}
    llm = claude(stream=stream, extra_params={"tools": [web_search]})
    assert run_exec(llm)[0] == "found"
    first, second = mock_http.bodies()
    assert first["tools"] == second["tools"] == [web_search]
    assert second["messages"] == [user(text("hi")), assistant(*paused)]

    mock_http.handler = lambda _req: reply(stream, *paused, stop="pause_turn")
    with pytest.raises(ToolLoopLimitError):
        run_exec(llm)


@both
def test_output_that_misses_the_schema_is_discarded(mock_http, stream):
    mock_http.handler = lambda _req: reply(stream, text("{"), stop="schema_enforcement_failed")
    with pytest.raises(ResponseError, match="schema_enforcement_failed"):
        call_once(claude(stream=stream))


def failure(kind):
    return {"type": "error", "error": {"type": kind, "message": "Overloaded"}}


def test_stream_failure_before_text(mock_http):
    llm = claude(stream=True)
    thought = list(block_events(0, thinking(1)))
    replies(
        mock_http,
        sse(start(), *thought, failure("overloaded_error")),
        sse(start(), *thought, error=httpx.ReadError("dropped")),
        sse(*events(text("ok"))),
    )
    turn = call_once(llm, on_chunk=print)
    assert (turn.content, turn.reasoning["data"]) == ("ok", [text("ok")])

    replies(mock_http, sse(failure("invalid_request_error")))
    with pytest.raises(ResponseError) as exc:
        call_once(llm)
    assert exc.value.code == "invalid_request_error"


@pytest.mark.parametrize("end", [failure("overloaded_error"), None], ids=["error", "closed"])
def test_stream_failure_after_text(mock_http, end):
    sent = [start(), *block_events(0, text("partial"))]
    mock_http.handler = lambda _req: sse(*sent, *([end] if end else []))
    chunks = []
    with pytest.raises(StreamInterruptedError) as exc:
        call_once(claude(stream=True), on_chunk=chunks.append)
    assert exc.value.partial_content == "".join(chunks) == "partial"
    assert len(mock_http.requests) == 1


def test_stream_skips_unknown_deltas(mock_http):
    citation = {"type": "web_search_result_location", "url": "https://x.example"}
    opening, *rest = block_events(0, text("ab"))
    cite = {"type": "content_block_delta", "index": 0, "delta": {"type": "citations_delta", "citation": citation}}
    *_, end, stop = events()
    mock_http.handler = lambda _req: sse(start(), opening, cite, *rest, end, stop)
    turn = call_once(claude(stream=True))
    assert turn.reasoning["data"] == [text("ab")]


@both
def test_unusable_tool_input_goes_back_with_its_thinking(mock_http, stream):
    broken = {**call(1), "input": '{"text": "t' if stream else [1]}
    replies(mock_http, reply(stream, thinking(1), broken, stop="tool_use"), reply(stream, text("ok")))
    assert run_exec(claude(stream=stream), tools=[ECHO])[0] == "ok"
    sent = mock_http.bodies()[1]["messages"]
    assert sent[1] == assistant(thinking(1), {**call(1), "input": {}})
    assert "arguments" in sent[2]["content"][0]["content"]


def test_only_required_options_are_sent(mock_http):
    mock_http.handler = lambda _req: reply(False, text("ok"))
    call_once(claude())
    assert mock_http.bodies()[0] == {
        "model": "claude-opus-5-6",
        "messages": [user(text("hi"))],
        "max_tokens": 64000,
        "cache_control": {"type": "ephemeral"},
        "stream": False,
    }


def test_options_are_left_to_the_api(mock_http):
    mock_http.handler = lambda _req: reply(False, text("ok"))
    llm = create_text_provider(
        "anthropic",
        model="claude-haiku-4-5",
        api_key="k",
        temperature=0.7,
        reasoning_effort="xhigh",
        extra_params={"stop_sequences": ["x"], "cache_control": None, "thinking": {"type": "disabled"}},
    )
    source = [URL, "claude-haiku-4-5"]
    old = {"role": "assistant", "content": "a", "reasoning": {"source": source, "data": [thinking(1), text("a")]}}
    call_once(llm, [old, *HI])
    body = mock_http.bodies()[0]
    assert body["temperature"] == 0.7
    assert body["output_config"] == {"effort": "xhigh"}
    assert body["stop_sequences"] == ["x"]
    assert body["cache_control"] is None
    assert body["thinking"] == {"type": "disabled"}  # block_binding is an error with thinking off


def test_response_format(mock_http):
    mock_http.handler = lambda _req: reply(False, text("{}"))
    llm = claude(reasoning_effort="low")
    schema = {"type": "object", "properties": {}, "additionalProperties": False}
    llm.response_format = {"type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": schema}}
    call_once(llm)
    config = {"effort": "low", "format": {"type": "json_schema", "schema": schema}}
    assert mock_http.bodies()[0]["output_config"] == config

    llm.response_format = {"type": "json_object"}
    with pytest.raises(ValueError, match="json_schema"):
        call_once(llm)
    assert len(mock_http.requests) == 1
