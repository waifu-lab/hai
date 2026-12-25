import asyncio
import json

import httpx
import pytest

from hai.core import Flow
from hai.providers import (
    TEXT_PROVIDERS,
    Anthropic,
    GoogleText,
    OllamaText,
    OpenAICompatibleText,
    OpenAIEmbedding,
    OpenAIText,
    StreamInterruptedError,
    ToolLoopLimitError,
    create_text_provider,
)
from hai.tool import tool


@pytest.fixture(autouse=True)
def no_api_keys(monkeypatch):
    for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(var, raising=False)


def chat_response(content="hi", tool_calls=None):
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return httpx.Response(
        200,
        json={
            "choices": [{"message": message, "finish_reason": "tool_calls" if tool_calls else "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )


def chat(**options):
    return OpenAICompatibleText(base_url="https://chat.example/v1/chat/completions", api_key="k", **options)


def test_missing_api_key_names_the_env_var():
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        OpenAIText()
    with pytest.raises(ValueError, match="GEMINI_API_KEY or GOOGLE_API_KEY"):
        GoogleText()


def test_api_key_read_from_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    monkeypatch.setenv("GOOGLE_API_KEY", "g-env")
    assert OpenAIText().api_key == "sk-env"
    assert create_text_provider("openai", model="gpt-4o-mini").api_key == "sk-env"
    assert GoogleText().api_key == "g-env"
    assert OpenAIText(api_key="sk-arg").api_key == "sk-arg"


def test_base_url_override(mock_http):
    mock_http.handler = lambda _req: chat_response("from proxy")
    llm = GoogleText(api_key="k", base_url="https://proxy.example/v1/chat/completions")
    context = asyncio.run(Flow(llm).run({"messages": [{"role": "user", "content": "hi"}]}))
    assert context["assistant_message"] == "from proxy"
    assert str(mock_http.requests[0].url) == "https://proxy.example/v1/chat/completions"
    assert OpenAIText(api_key="k", base_url="https://a.example").base_url == "https://a.example"


def test_openai_compatible_without_key_ignores_env(monkeypatch, mock_http):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    mock_http.handler = lambda _req: chat_response()
    url = "http://localhost:1234/v1/chat/completions"
    llm = create_text_provider(
        "openai_compatible",
        model="local",
        base_url=url,
        max_tokens=100,
        reasoning_effort="low",
        extra_params={"seed": 42},
    )
    asyncio.run(llm.call_once([{"role": "user", "content": "hi"}]))
    request = mock_http.requests[0]
    assert str(request.url) == url
    assert "authorization" not in request.headers
    payload = mock_http.bodies()[0]
    assert payload["max_tokens"] == 100
    assert payload["reasoning_effort"] == "low"
    assert payload["seed"] == 42


@pytest.mark.parametrize("provider", ["google", "openai_compatible"])
def test_create_text_provider_base_url_and_key(provider, mock_http):
    mock_http.handler = lambda _req: chat_response()
    url = "https://proxy.example/v1/chat/completions"
    llm = create_text_provider(provider, model="test", api_key="k", base_url=url)
    asyncio.run(llm.exec({"messages": [{"role": "user", "content": "hi"}]}))
    request = mock_http.requests[0]
    assert str(request.url) == url
    assert request.headers["authorization"] == "Bearer k"


def test_openai_compatible_requires_base_url():
    with pytest.raises(TypeError, match="base_url"):
        create_text_provider("openai_compatible", model="local")


def test_openai_compatible_empty_key():
    llm = OpenAICompatibleText(base_url="http://localhost:1234/v1/chat/completions", api_key="")
    assert "Authorization" not in llm._headers()


def test_text_providers():
    assert "openai_compatible" in TEXT_PROVIDERS
    assert "gptsovits" not in TEXT_PROVIDERS


def test_tool_loop_stops_at_max_rounds(mock_http):
    @tool
    def ping() -> str:
        """Ping."""
        return "pong"

    call = [{"id": "c1", "type": "function", "function": {"name": "ping", "arguments": "{}"}}]
    mock_http.handler = lambda _req: chat_response("", tool_calls=call)
    llm = chat(max_tool_rounds=2)
    with pytest.raises(ToolLoopLimitError):
        asyncio.run(llm.exec({"messages": [{"role": "user", "content": "hi"}], "tools": [ping]}))
    # Two allowed rounds, the third request triggers the limit
    assert len(mock_http.requests) == 3


def test_streaming_node_passes_chunks_to_on_chunk(mock_http):
    events = [
        {"choices": [{"delta": {"content": "Hel"}}]},
        {"choices": [{"delta": {"content": "lo"}, "finish_reason": "stop"}]},
    ]
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    mock_http.handler = lambda _req: httpx.Response(200, text=body)

    chunks = []
    llm = chat(stream=True)
    context = asyncio.run(llm_run(llm, chunks.append))
    assert chunks == ["Hel", "lo"]
    assert context["assistant_message"] == "Hello"


async def llm_run(llm, on_chunk):
    context = {"messages": [{"role": "user", "content": "hi"}], "on_chunk": on_chunk}
    await llm.exec(context)
    return context


def test_embedding_retries_on_5xx(mock_http):
    responses = iter([httpx.Response(503), httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1]}]})])
    mock_http.handler = lambda _req: next(responses)
    context = {"input": "hello"}
    asyncio.run(OpenAIEmbedding(api_key="k").exec(context))
    assert context["embeddings"] == [[0.1]]
    assert len(mock_http.requests) == 2


def test_anthropic_models_uses_native_headers_and_pages(mock_http):
    pages = iter(
        [
            {"data": [{"id": "claude-a"}], "has_more": True, "last_id": "claude-a"},
            {"data": [{"id": "claude-b"}], "has_more": False, "last_id": "claude-b"},
        ]
    )
    mock_http.handler = lambda _req: httpx.Response(200, json=next(pages))
    models = asyncio.run(Anthropic(api_key="ak").models())
    assert models == ["claude-a", "claude-b"]
    first, second = mock_http.requests
    assert first.headers["x-api-key"] == "ak"
    assert "anthropic-version" in first.headers
    assert "authorization" not in first.headers
    assert second.url.params["after_id"] == "claude-a"


HI = [{"role": "user", "content": "hi"}]
CALL = {"id": "c1", "type": "function", "function": {"name": "echo", "arguments": '{"text": "yo"}'}}
CALL_EVENTS = [
    {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "echo", "arguments": ""}}]}}]},
    {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"text": '}}]}}]},
    {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"yo"}'}}]}}]},
    {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
]
USAGE = {
    "prompt_tokens": 3,
    "completion_tokens": 4,
    "total_tokens": 7,
    "prompt_tokens_details": {"cached_tokens": 2},
    "completion_tokens_details": {"reasoning_tokens": 1},
}
PARSED_USAGE = {"input": 3, "output": 4, "total": 7, "cached": 2, "reasoning": 1}
NO_USAGE = dict.fromkeys(PARSED_USAGE, 0)


@tool
def echo(text: str) -> str:
    """Echo.

    Args:
        text: text
    """
    return text


def text_events(*chunks):
    return [{"choices": [{"delta": {"content": c}}]} for c in chunks] + [
        {"choices": [{"delta": {}, "finish_reason": "stop"}]}
    ]


def sse(events, done=True, error=None):
    """A streamed response; *error* is raised after the last event, as a dropped connection would."""

    async def body():
        for event in events:
            yield f"data: {json.dumps(event)}\n\n".encode()
        if error:
            raise error
        if done:
            yield b"data: [DONE]\n\n"

    return httpx.Response(200, content=body())


def reply_with(mock_http, *responses):
    remaining = iter(responses)
    mock_http.handler = lambda _req: next(remaining)


def raw_response(message, finish_reason="stop", **extra):
    return httpx.Response(200, json={"choices": [{"message": message, "finish_reason": finish_reason}], **extra})


def run_exec(llm, **context):
    context = {"messages": HI, **context}
    return asyncio.run(llm.exec(context)), context


@pytest.mark.parametrize("stream", [False, True])
def test_plain_string_reasoning_is_dropped(mock_http, stream):
    """Ollama and OpenRouter name their field ``reasoning`` too."""
    message = {"role": "assistant", "content": "", "tool_calls": [CALL], "reasoning": "hmm"}
    thought = {"choices": [{"delta": {"reasoning": "hmm"}}]}
    first = sse([thought, *CALL_EVENTS]) if stream else raw_response(message, "tool_calls")

    def last():
        return sse([thought, *text_events("x")]) if stream else raw_response({"content": "x", "reasoning": "hmm"})

    reply_with(mock_http, first, last(), last())
    llm = chat(stream=stream)
    assert run_exec(llm, tools=[echo])[0] == "x"
    assert "reasoning" not in mock_http.bodies()[1]["messages"][1]
    turn = asyncio.run(llm.call_once([*HI, message]))
    assert (turn.content, turn.reasoning) == ("x", None)
    assert "reasoning" not in mock_http.bodies()[2]["messages"][1]


@pytest.mark.parametrize("arguments", ['{"text": "a', "[1]", "null", " "])
@pytest.mark.parametrize("provider", ["openai", "openai_compatible", "anthropic", "google", "ollama"])
def test_unusable_tool_arguments_in_history(mock_http, provider, arguments):
    """The call failed when the model made it; its result stays, but the arguments would be rejected."""
    mock_http.handler = lambda _req: httpx.Response(400)
    broken = {**CALL, "function": {"name": "echo", "arguments": arguments}}
    messages = [
        *HI,
        {"role": "assistant", "content": "", "tool_calls": [broken, {**CALL, "id": "c2"}]},
        {"role": "tool", "tool_call_id": "c1", "content": "error"},
        {"role": "tool", "tool_call_id": "c2", "content": "yo"},
    ]
    before = json.dumps(messages)
    llm = create_text_provider(provider, "m", "k", base_url="https://chat.example")
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(llm.call_once(messages))
    body = mock_http.bodies()[0]
    if provider == "openai":
        sent = [json.loads(item["arguments"]) for item in body["input"] if item.get("type") == "function_call"]
    elif provider == "anthropic":
        sent = [block["input"] for block in body["messages"][1]["content"]]
    else:
        sent = [json.loads(call["function"]["arguments"]) for call in body["messages"][1]["tool_calls"]]
    assert sent == [{}, {"text": "yo"}]
    assert json.dumps(messages) == before


def test_stream_nulls(mock_http):
    parts = [
        {"index": 0, "id": "c1", "function": {"name": "echo", "arguments": None}},
        {"index": 0, "id": None, "function": {"name": None, "arguments": '{"text": "yo"}'}},
        {"index": 0, "function": None},
    ]
    deltas = [{"content": "x", "tool_calls": None}, *({"tool_calls": [part]} for part in parts), None]
    mock_http.handler = lambda _req: sse([{"choices": [{"delta": delta}]} for delta in deltas])
    turn = asyncio.run(chat(stream=True).call_once(HI))
    assert (turn.content, turn.tool_calls) == ("x", [CALL])


def test_exec_tool_loop_sends_model_message_back_unchanged(mock_http):
    message = {"role": "assistant", "content": "", "tool_calls": [CALL], "refusal": None}
    reply_with(mock_http, raw_response(message, "tool_calls"), chat_response("done"))
    result, context = run_exec(chat(), tools=[echo])
    assert result == context["assistant_message"] == "done"
    # The final answer is not appended, and the caller's list is not modified
    assert context["messages"] == [*HI, message, {"role": "tool", "tool_call_id": "c1", "content": "yo"}]
    assert len(HI) == 1
    assert context["openai_response"]["choices"][0]["message"]["content"] == "done"
    first, second = mock_http.bodies()
    assert first["stream"] is False
    assert "stream_options" not in first
    assert second == {**first, "messages": context["messages"]}


def test_exec_stream_tool_loop(mock_http):
    reply_with(mock_http, sse(CALL_EVENTS), sse(text_events("do", "ne")))
    result, context = run_exec(chat(stream=True), tools=[echo])
    assert result == context["assistant_message"] == "done"
    assert context["messages"] == [
        *HI,
        {"role": "assistant", "content": None, "tool_calls": [CALL]},
        {"role": "tool", "tool_call_id": "c1", "content": "yo"},
    ]
    assert "openai_response" not in context
    first, second = mock_http.bodies()
    assert first["stream"] is True
    assert first["stream_options"] == {"include_usage": True}
    assert second == {**first, "messages": context["messages"]}


def test_stream_tool_loop_stops_at_max_rounds(mock_http):
    mock_http.handler = lambda _req: sse(CALL_EVENTS)
    with pytest.raises(ToolLoopLimitError):
        run_exec(chat(stream=True, max_tool_rounds=2), tools=[echo])
    assert len(mock_http.requests) == 3


def test_tool_calls_finish_without_any_call(mock_http):
    """Non-stream asks the model again; stream takes it as the final answer."""
    empty = {"role": "assistant", "content": "x"}
    reply_with(mock_http, raw_response(empty, "tool_calls"), chat_response("done"))
    result, context = run_exec(chat(), tools=[echo])
    assert result == "done"
    assert context["messages"] == [*HI, empty]

    reply_with(mock_http, sse([{"choices": [{"delta": {"content": "x"}, "finish_reason": "tool_calls"}]}]))
    result, context = run_exec(chat(stream=True), tools=[echo])
    assert result == "x"
    assert context["messages"] == HI


def test_exec_tool_calls_without_tools_are_not_run(mock_http):
    reply_with(mock_http, raw_response({"content": None, "tool_calls": [CALL]}, "tool_calls"), sse(CALL_EVENTS))
    assert run_exec(chat())[0] is None
    assert run_exec(chat(stream=True))[0] == ""


def test_exec_null_content(mock_http):
    """Non-stream passes null through (and cannot parse it as JSON); call_once turns it into an empty string."""
    mock_http.handler = lambda _req: raw_response({"content": None})
    llm = chat()
    result, context = run_exec(llm)
    assert result is None
    assert context["assistant_message"] is None
    assert asyncio.run(llm.call_once(HI)).content == ""
    llm.response_format = {"type": "json_object"}
    with pytest.raises(TypeError):
        run_exec(llm)


@pytest.mark.parametrize("stream", [False, True])
def test_null_usage_counts_as_not_provided(mock_http, stream):
    def reply(usage):
        if stream:
            return sse([{"choices": [], "usage": usage}, *text_events("ok")])
        return raw_response({"content": "ok"}, usage=usage)

    llm = chat(stream=stream)
    mock_http.handler = lambda _req: reply(None)
    assert run_exec(llm)[0] == "ok"
    assert asyncio.run(llm.call_once(HI)).usage == NO_USAGE

    mock_http.handler = lambda _req: reply({**USAGE, "prompt_tokens_details": None, "completion_tokens_details": None})
    assert asyncio.run(llm.call_once(HI)).usage == {**PARSED_USAGE, "cached": 0, "reasoning": 0}


def test_stream_usage_on_events_with_choices(mock_http):
    """The last usage wins, and a null after it does not reset it."""
    first, last = text_events("ok")
    events = [
        {**first, "usage": {**USAGE, "completion_tokens": 1}},
        {**last, "usage": USAGE},
        {"choices": [], "usage": None},
    ]
    mock_http.handler = lambda _req: sse(events)
    turn = asyncio.run(chat(stream=True).call_once(HI))
    assert turn.usage == PARSED_USAGE
    assert (turn.content, turn.finish_reason) == ("ok", "stop")


def test_exec_json_response_format(mock_http):
    llm = chat()
    llm.response_format = {"type": "json_object"}
    reply_with(mock_http, chat_response('{"a": 1}'), chat_response("nope"))

    result, context = run_exec(llm)
    assert result == context["parsed_response"] == {"a": 1}
    assert context["assistant_message"] == '{"a": 1}'
    assert "parse_error" not in context
    assert mock_http.bodies()[0]["response_format"] == {"type": "json_object"}

    result, context = run_exec(llm)
    assert result == "nope"
    assert context["parse_error"] == "Failed to parse JSON response"
    assert "parsed_response" not in context


def test_stream_does_not_parse_json_response_format(mock_http):
    llm = chat(stream=True)
    llm.response_format = {"type": "json_object"}
    reply_with(mock_http, sse(text_events('{"a": 1}')))
    result, context = run_exec(llm)
    assert result == '{"a": 1}'
    assert "parsed_response" not in context


@pytest.mark.parametrize("stream", [False, True])
def test_call_once_returns_tool_calls_and_usage(mock_http, stream):
    response = (
        sse([*CALL_EVENTS, {"choices": [], "usage": USAGE}])
        if stream
        else raw_response({"content": None, "tool_calls": [CALL]}, "tool_calls", usage=USAGE)
    )
    reply_with(mock_http, response)
    turn = asyncio.run(chat(stream=stream).call_once(HI, tools=[echo], system_prompt="sys"))
    assert turn.model_dump() == {
        "content": "",
        "tool_calls": [CALL],
        "finish_reason": "tool_calls",
        "usage": PARSED_USAGE,
        "reasoning": None,
    }
    assert mock_http.bodies()[0]["messages"] == [{"role": "system", "content": "sys"}, *HI]


@pytest.mark.parametrize("stream", [False, True])
def test_call_once_defaults(mock_http, stream):
    message = {"choices": [{"delta": {"content": "x"}}]} if stream else {"content": "x"}
    reply_with(mock_http, sse([message]) if stream else raw_response(message, None))
    turn = asyncio.run(chat(stream=stream).call_once(HI))
    assert turn.model_dump() == {
        "content": "x",
        "tool_calls": [],
        "finish_reason": "",
        "usage": NO_USAGE,
        "reasoning": None,
    }


def test_no_choices_raises(mock_http):
    mock_http.handler = lambda _req: httpx.Response(200, json={"error": "x"})
    llm = chat()
    with pytest.raises(ValueError, match="no choices"):
        run_exec(llm)
    with pytest.raises(ValueError, match="no choices"):
        asyncio.run(llm.call_once(HI))


def test_async_on_chunk(mock_http):
    chunks = []

    async def on_chunk(chunk):
        chunks.append(chunk)

    mock_http.handler = lambda _req: sse(text_events("a", "b"))
    llm = chat(stream=True)
    run_exec(llm, on_chunk=on_chunk)
    asyncio.run(llm.call_once(HI, on_chunk=on_chunk))
    assert chunks == ["a", "b", "a", "b"]


def test_parallel_tool_calls_are_ordered_by_index(mock_http):
    def delta(index, **call):
        return {"choices": [{"delta": {"tool_calls": [{"index": index, **call}]}}]}

    events = [
        delta(1, id="b", function={"name": "two", "arguments": "{}"}),
        delta(0, id="a", function={"name": "one", "arguments": "{}"}),
    ]
    reply_with(mock_http, sse(events))
    turn = asyncio.run(chat(stream=True).call_once(HI))
    assert [c["id"] for c in turn.tool_calls] == ["a", "b"]


def test_stream_retries_before_any_text(mock_http):
    dropped = httpx.ReadError("dropped")
    chunks = []
    reply_with(mock_http, httpx.Response(503), httpx.Response(429), sse(text_events("ok")))
    llm = chat(stream=True)
    assert asyncio.run(llm.call_once(HI, on_chunk=chunks.append)).content == "ok"

    # Tool-call fragments are not text: the turn is retried and the fragments discarded
    reply_with(mock_http, sse(CALL_EVENTS[:2], error=dropped), sse(CALL_EVENTS))
    assert asyncio.run(llm.call_once(HI, on_chunk=chunks.append)).tool_calls == [CALL]

    # Nobody has seen the text when there is no on_chunk
    reply_with(mock_http, sse(text_events("lost"), error=dropped), sse(text_events("ok")))
    assert asyncio.run(llm.call_once(HI)).content == "ok"
    assert chunks == ["ok"]


def test_stream_interrupted_after_text_is_not_retried(mock_http):
    mock_http.handler = lambda _req: sse(text_events("par", "tial"), error=httpx.ReadError("dropped"))
    chunks = []
    with pytest.raises(StreamInterruptedError) as exc:
        run_exec(chat(stream=True), on_chunk=chunks.append)
    assert exc.value.partial_content == "partial"
    assert isinstance(exc.value.cause, httpx.ReadError)
    assert chunks == ["par", "tial"]
    assert len(mock_http.requests) == 1


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(("status", "requests"), [(400, 1), (429, 3), (500, 3)])
def test_http_errors(mock_http, caplog, stream, status, requests):
    mock_http.handler = lambda _req: httpx.Response(status, text="bad things")
    with pytest.raises(httpx.HTTPStatusError):
        run_exec(chat(stream=stream))
    assert len(mock_http.requests) == requests
    # Only streaming logs the body of a 4xx
    assert ("bad things" in caplog.text) == (stream and status < 500)


def test_stream_without_done_warns(mock_http):
    llm = chat(stream=True)
    mock_http.handler = lambda _req: sse(text_events("x"), done=False)
    with pytest.warns(UserWarning, match=r"\[DONE\]"):
        assert run_exec(llm)[0] == "x"


def test_stream_skips_malformed_lines(mock_http):
    body = f": ping\n\ndata: {{oops\n\ndata: {json.dumps(text_events('x')[0])}\n\ndata: [DONE]\n\n"
    mock_http.handler = lambda _req: httpx.Response(200, text=body)
    assert run_exec(chat(stream=True))[0] == "x"


THINKING = {"reasoning_effort": "low"}


@pytest.mark.parametrize(
    ("cls", "limit_field", "options"),
    [
        (OpenAICompatibleText, "max_tokens", {"base_url": "https://chat.example"}),
        (OpenAICompatibleText, "max_tokens", {"base_url": "https://chat.example", **THINKING}),
        (GoogleText, "max_tokens", {}),
        (OllamaText, "max_tokens", {}),
    ],
)
def test_temperature_and_max_tokens_are_sent_only_when_given(mock_http, cls, limit_field, options):
    mock_http.handler = lambda _req: chat_response()
    asyncio.run(cls(api_key="k", **options).call_once(HI))
    asyncio.run(cls(api_key="k", temperature=1, max_tokens=2000, **options).call_once(HI))
    default, explicit = mock_http.bodies()
    assert not {"temperature", "max_tokens", "max_completion_tokens"} & default.keys()
    assert explicit["temperature"] == 1
    assert explicit[limit_field] == 2000


@pytest.mark.parametrize("provider", ["openai", "openai_compatible", "anthropic", "google", "ollama"])
def test_timeout(mock_http, provider):
    """Reasoning can stay silent for minutes, while an unreachable host is noticed quickly."""
    mock_http.handler = lambda _req: httpx.Response(400)
    for options in ({}, {"timeout": 42}):
        llm = create_text_provider(provider, "m", "k", base_url="https://chat.example", **options)
        with pytest.raises(httpx.HTTPStatusError):
            asyncio.run(llm.call_once(HI))
    default, custom = (request.extensions["timeout"] for request in mock_http.requests)
    assert (default["read"], default["connect"]) == (600, 10)
    assert set(custom.values()) == {42}


@pytest.mark.parametrize("provider", ["openai", "openai_compatible", "anthropic", "google"])
def test_temperature_with_reasoning_is_left_to_the_api(mock_http, provider):
    mock_http.handler = lambda _req: httpx.Response(400)
    url = "https://chat.example"
    llm = create_text_provider(provider, "m", "k", base_url=url, temperature=0.7, reasoning_effort="low")
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(llm.call_once(HI))
    assert mock_http.bodies()[0]["temperature"] == 0.7


DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"


def deepseek(model="deepseek-flash", base_url=DEEPSEEK_URL, **options):
    return OpenAICompatibleText(base_url=base_url, model=model, api_key="k", **options)


def thinking_reply(stream, thought, content=None, call=False):
    """One reply that thinks, then answers or calls ``echo``."""
    if not stream:
        message = {"role": "assistant", "content": content, "reasoning_content": thought}
        if call:
            message["tool_calls"] = [CALL]
        return raw_response(message, "tool_calls" if call else "stop")
    thoughts = [{"choices": [{"delta": {"content": None, "reasoning_content": part}}]} for part in thought]
    return sse([*thoughts, *(CALL_EVENTS if call else text_events(content))])


def sent_reasoning(body):
    """reasoning_content of each assistant message in a request, None where it is absent."""
    assert not any("reasoning" in m for m in body["messages"])
    return [m.get("reasoning_content") for m in body["messages"] if m["role"] == "assistant"]


@pytest.mark.parametrize("stream", [False, True])
def test_exec_sends_reasoning_back_through_tool_loop(mock_http, stream):
    reply_with(
        mock_http,
        thinking_reply(stream, "one", call=True),
        thinking_reply(stream, "two", call=True),
        thinking_reply(stream, "three", "done"),
    )
    chunks = []
    result, context = run_exec(deepseek(stream=stream), tools=[echo], on_chunk=chunks.append)
    assert result == "done"
    assert chunks == (["done"] if stream else [])
    assert [sent_reasoning(b) for b in mock_http.bodies()] == [[], ["one"], ["one", "two"]]
    # The conversation keeps the tagged form, so another provider can take it over
    assert "reasoning_content" not in context["messages"][1]
    assert context["messages"][1]["reasoning"]["data"] == "one"
    if not stream:
        assert context["openai_response"]["choices"][0]["message"]["reasoning_content"] == "three"


@pytest.mark.parametrize("stream", [False, True])
def test_call_once_reasoning_goes_back_only_to_its_source(mock_http, stream):
    reply_with(mock_http, thinking_reply(stream, "one", call=True), thinking_reply(stream, "two", "ok"))
    llm = deepseek(stream=stream)
    messages = list(HI)
    for _ in range(2):
        turn = asyncio.run(llm.call_once(messages, tools=[echo]))
        messages.append({"role": "assistant", "content": turn.content, "reasoning": turn.reasoning})
    messages = json.loads(json.dumps(messages))  # survives being stored
    before = json.dumps(messages)

    mock_http.handler = lambda _req: chat_response()
    for other in (deepseek(), deepseek(model="deepseek-v4-pro"), deepseek(base_url="https://other.example")):
        asyncio.run(other.call_once(messages))
    same, other_model, other_url = (sent_reasoning(b) for b in mock_http.bodies()[2:] if not b["stream"])
    assert same == ["one", "two"]
    assert other_model == other_url == [None, None]
    assert json.dumps(messages) == before


@pytest.mark.parametrize("stream", [False, True])
def test_no_reasoning(mock_http, stream):
    mock_http.handler = lambda _req: sse(text_events("x")) if stream else raw_response({"content": "x"})
    llm = deepseek(stream=stream)
    turn = asyncio.run(llm.call_once(HI))
    assert turn.reasoning is None
    asyncio.run(llm.call_once([{"role": "assistant", "content": turn.content, "reasoning": turn.reasoning}]))
    assert mock_http.bodies()[1]["messages"] == [{"role": "assistant", "content": "x"}]


def test_stream_dropped_while_reasoning_is_retried(mock_http):
    thought = {"choices": [{"delta": {"reasoning_content": "lost"}}]}
    reply_with(mock_http, sse([thought], error=httpx.ReadError("dropped")), thinking_reply(True, "kept", "ok"))
    chunks = []
    turn = asyncio.run(deepseek(stream=True).call_once(HI, on_chunk=chunks.append))
    assert turn.reasoning["data"] == "kept"
    assert chunks == ["ok"]
