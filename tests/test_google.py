import asyncio
import json

import httpx
import pytest

from hai.providers import GoogleText, OpenAICompatibleText, StreamInterruptedError, create_text_provider
from hai.tool import ImageResult, Tool

URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
HI = [{"role": "user", "content": "hi"}]
PARAMETERS = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}
ECHO = Tool(name="echo", description="Echo.", parameters=PARAMETERS, func=lambda text: text)
USAGE = {"prompt_tokens": 50, "completion_tokens": 30, "total_tokens": 80}


def call(n):
    return {
        "id": f"function-call-{n}",
        "type": "function",
        "function": {"name": "echo", "arguments": f'{{"text":"t{n}"}}'},
    }


def signed(n):
    """The first of parallel calls carries the signature, a request without it is answered 400."""
    return {**call(n), "extra_content": {"google": {"thought_signature": f"sig{n}"}}}


def result(n):
    return {"role": "tool", "tool_call_id": f"function-call-{n}", "content": f"t{n}"}


def sse(*events, error=None):
    async def body():
        for event in events:
            yield f"data: {json.dumps(event)}\n\n".encode()
        if error:
            raise error
        yield b"data: [DONE]\n\n"

    return httpx.Response(200, content=body())


def reply(stream, *calls, content=None, finish=None):
    finish = finish or ("tool_calls" if calls else "stop")
    if not stream:
        message = {"role": "assistant", "content": content}
        if calls:
            message["tool_calls"] = list(calls)
        choice = {"index": 0, "message": message, "finish_reason": finish}
        return httpx.Response(200, json={"choices": [choice], "usage": USAGE})
    deltas = [{"role": "assistant", "content": part} for part in content or ""]
    deltas += [{"tool_calls": [{"index": i, **c}]} for i, c in enumerate(calls)]
    events = [{"choices": [{"index": 0, "delta": delta}]} for delta in deltas]
    return sse(*events, {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "usage": USAGE})


def replies(mock_http, *responses):
    remaining = iter(responses)
    mock_http.handler = lambda _req: next(remaining)


def gemini(model="gemini-helium", **options):
    return GoogleText(api_key="k", model=model, **options)


def call_once(llm, messages=HI, **options):
    return asyncio.run(llm.call_once(messages, **options))


def run_exec(llm, **context):
    context = {"messages": HI, **context}
    return asyncio.run(llm.exec(context)), context


def assistant(turn, **changes):
    """The message a caller keeps, after being stored."""
    message = {"role": "assistant", "content": turn.content, "tool_calls": turn.tool_calls, "reasoning": turn.reasoning}
    return json.loads(json.dumps({**message, **changes}))


both = pytest.mark.parametrize("stream", [False, True])


@both
def test_two_tool_rounds_send_signatures_back(mock_http, stream):
    replies(
        mock_http,
        reply(stream, signed(1), content="Let me check."),
        reply(stream, signed(2), call(3)),
        reply(stream, content="done"),
    )
    llm = gemini(stream=stream, reasoning_effort="xhigh", max_tokens=5000)
    answer, context = run_exec(llm, tools=[ECHO])

    assert answer == "done"
    request = mock_http.requests[0]
    assert str(request.url) == URL
    assert request.headers["authorization"] == "Bearer k"
    first, second, third = mock_http.bodies()
    assert first == {
        "model": "gemini-helium",
        "max_tokens": 5000,
        "tools": [ECHO.to_dict()],
        "tool_choice": "auto",
        "reasoning_effort": "xhigh",
        "messages": HI,
        "stream": stream,
        **({"stream_options": {"include_usage": True}} if stream else {}),
    }
    history = [*HI, {"role": "assistant", "content": "Let me check.", "tool_calls": [signed(1)]}, result(1)]
    assert second == {**first, "messages": history}
    history += [{"role": "assistant", "content": None, "tool_calls": [signed(2), call(3)]}, result(2), result(3)]
    assert third == {**first, "messages": history}
    # The conversation keeps plain Chat calls, so another provider can take it over
    assert context["messages"][1]["tool_calls"] == [call(1)]


@both
def test_call_once_result(mock_http, stream):
    mock_http.handler = lambda _req: reply(stream, signed(1), call(2), content="ab")
    turn = call_once(gemini(stream=stream), tools=[ECHO])
    assert (turn.content, turn.tool_calls, turn.finish_reason) == ("ab", [call(1), call(2)], "tool_calls")
    assert turn.usage == {"input": 50, "output": 30, "total": 80, "cached": 0, "reasoning": 0}
    assert turn.reasoning == {"source": [URL, "gemini-helium"], "data": [signed(1)]}
    mock_http.handler = lambda _req: reply(stream, content="ab")
    assert call_once(gemini(stream=stream)).reasoning is None


def test_signature_goes_back_only_to_its_source_and_call(mock_http):
    mock_http.handler = lambda _req: reply(False, signed(1), call(2))
    turn = call_once(gemini(), tools=[ECHO])
    message = assistant(turn)
    edited = {**call(1), "function": {"name": "echo", "arguments": "{}"}}
    call_once(gemini(), [message])
    call_once(gemini("gemini-4-carbon"), [message])
    call_once(OpenAICompatibleText(base_url="https://other.example"), [message])
    call_once(gemini(), [assistant(turn, tool_calls=[edited, call(2)])])
    call_once(gemini(), [assistant(turn, tool_calls=None)])
    same, other_model, other_api, changed, dropped = (b["messages"][0] for b in mock_http.bodies()[1:])
    assert same["tool_calls"] == [signed(1), call(2)]
    assert other_model["tool_calls"] == other_api["tool_calls"] == [call(1), call(2)]
    assert changed["tool_calls"] == [edited, call(2)]
    assert dropped["tool_calls"] is None
    assert not any("reasoning_content" in m for m in (same, other_model, other_api, changed, dropped))


@both
def test_continued_after_truncation(mock_http, stream):
    """As Shuvi does it: leave out the cut off calls, then join content and data of both parts."""
    replies(
        mock_http,
        reply(stream, signed(1), content="Hel", finish="length"),
        reply(stream, signed(2), content="lo"),
        reply(stream, content="ok"),
    )
    llm = gemini(stream=stream)
    first, second = call_once(llm, tools=[ECHO]), call_once(llm, tools=[ECHO])
    assert first.finish_reason == "length"
    joined = {**second.reasoning, "data": first.reasoning["data"] + second.reasoning["data"]}
    call_once(llm, [assistant(second, content="Hello", reasoning=joined), result(2)])
    sent = mock_http.bodies()[2]["messages"]
    assert sent == [{"role": "assistant", "content": "Hello", "tool_calls": [signed(2)]}, result(2)]


def test_image_tool_results(mock_http):
    shot = Tool("echo", "", PARAMETERS, lambda text: ImageResult(text.encode(), "image/jpeg"))
    replies(mock_http, reply(False, signed(1), call(2)), reply(False, content="done"))
    run_exec(gemini(), tools=[shot])
    sent = mock_http.bodies()[1]["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "tool", "tool", "user", "user"]
    assert sent[4]["content"][1]["image_url"]["url"] == "data:image/jpeg;base64,dDE="


@both
def test_blocked_prompt_raises(mock_http, stream):
    blocked = {"choices": [], "usage": USAGE}
    mock_http.handler = lambda _req: sse(blocked) if stream else httpx.Response(200, json=blocked)
    with pytest.raises(ValueError, match="no choices"):
        call_once(gemini(stream=stream))


@both
def test_finish_reason_is_passed_on(mock_http, stream):
    mock_http.handler = lambda _req: reply(stream, content="ab", finish="content_filter")
    turn = call_once(gemini(stream=stream))
    assert (turn.content, turn.finish_reason) == ("ab", "content_filter")


def test_stream_failure(mock_http):
    event = {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, **signed(1)}]}}]}
    text = {"choices": [{"index": 0, "delta": {"content": "partial"}}]}
    dropped = httpx.ReadError("dropped")
    replies(mock_http, sse(event, error=dropped), reply(True, content="ok"), sse(text, error=dropped))
    turn = call_once(gemini(stream=True), on_chunk=lambda _chunk: None)
    assert (turn.content, turn.tool_calls, turn.reasoning) == ("ok", [], None)
    with pytest.raises(StreamInterruptedError):
        call_once(gemini(stream=True), on_chunk=lambda _chunk: None)


def test_options(mock_http):
    mock_http.handler = lambda _req: reply(False, content="{}")
    extra = {"extra_body": {"google": {"cached_content": "cachedContents/1"}}}
    llm = create_text_provider(
        "google", model="gemini-helium", api_key="k", temperature=0.3, reasoning_effort="low", extra_params=extra
    )
    llm.response_format = {"type": "json_schema", "json_schema": {"name": "answer", "schema": PARAMETERS}}
    call_once(llm)
    call_once(GoogleText(api_key="k"))
    full, default = mock_http.bodies()
    assert (full["temperature"], full["reasoning_effort"], full["extra_body"]) == (0.3, "low", extra["extra_body"])
    assert full["response_format"] == llm.response_format
    assert default == {"model": "gemini-3.5-flash-lite", "messages": HI, "stream": False}
