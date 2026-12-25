import asyncio
import json

import httpx
import pytest

from hai.providers import OpenAIText, ResponseError, StreamInterruptedError, create_text_provider
from hai.tool import Tool

URL = "https://api.openai.com/v1/responses"
HI = [{"role": "user", "content": "hi"}]
PARAMETERS = {
    "type": "object",
    "properties": {"text": {"type": "string"}, "times": {"type": "integer"}},
    "required": ["text"],
}
ECHO = Tool(name="echo", description="Echo.", parameters=PARAMETERS, func=lambda text, times=1: text * times)
USAGE = {
    "input_tokens": 81,
    "input_tokens_details": {"cached_tokens": 64, "cache_write_tokens": 0},
    "output_tokens": 1035,
    "output_tokens_details": {"reasoning_tokens": 1024},
    "total_tokens": 1116,
}


def reasoning(n):
    return {"id": f"rs_{n}", "type": "reasoning", "summary": [], "encrypted_content": f"gAAAA{n}"}


def call(n, name="echo"):
    return {
        "id": f"fc_{n}",
        "call_id": f"call_{n}",
        "type": "function_call",
        "name": name,
        "arguments": json.dumps({"text": f"t{n}"}),
        "status": "completed",
    }


def text(*parts, status="completed", **extra):
    content = [{"type": "output_text", "text": part, "annotations": [], "logprobs": []} for part in parts]
    return {"id": "msg_1", "type": "message", "role": "assistant", "status": status, "content": content, **extra}


REFUSAL = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "content": [{"type": "refusal", "refusal": "I'm sorry, I cannot assist with that request."}],
}


def body(*output, status="completed", reason=None, error=None, usage=USAGE):
    return {
        "id": "resp_1",
        "object": "response",
        "status": status,
        "error": error,
        "incomplete_details": reason and {"reason": reason},
        "output": list(output),
        "usage": usage,
    }


def sse(*events, error=None):
    """Events as the API sends them: an ``event:`` line, then ``data:``. There is no ``[DONE]``."""

    async def stream():
        for event in events:
            yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()
        if error:
            raise error

    return httpx.Response(200, content=stream())


def delta(value, kind="output_text"):
    return {"type": f"response.{kind}.delta", "item_id": "msg_1", "output_index": 0, "content_index": 0, "delta": value}


def events(*output, status="completed", **extra):
    """The event sequence of a whole response. Text arrives in two halves."""
    result = [{"type": "response.created", "response": body(status="in_progress", usage=None)}]
    for index, item in enumerate(output):
        # The encrypted reasoning in "added" may be incomplete, only "done" is usable
        started = {**item, "content": [], "arguments": "", "encrypted_content": "partial"}
        result.append({"type": "response.output_item.added", "output_index": index, "item": started})
        for part in item.get("content", []):
            kind = "refusal" if part["type"] == "refusal" else "output_text"
            value = part.get("text") or part.get("refusal")
            result += [delta(value[: len(value) // 2], kind), delta(value[len(value) // 2 :], kind)]
        if item["type"] == "function_call":
            result.append({"type": "response.function_call_arguments.delta", "delta": item["arguments"]})
        result.append({"type": "response.output_item.done", "output_index": index, "item": item})
    result.append({"type": f"response.{status}", "response": body(*output, status=status, **extra)})
    return result


def reply(stream, *output, **extra):
    return sse(*events(*output, **extra)) if stream else httpx.Response(200, json=body(*output, **extra))


def replies(mock_http, *responses):
    remaining = iter(responses)
    mock_http.handler = lambda _req: next(remaining)


def openai(model="gpt-6.3-astra", **options):
    return OpenAIText(api_key="k", model=model, **options)


def call_once(llm, messages=HI, **options):
    return asyncio.run(llm.call_once(messages, **options))


def run_exec(llm, messages=HI, **context):
    context = {"messages": messages, **context}
    return asyncio.run(llm.exec(context)), context


both = pytest.mark.parametrize("stream", [False, True])


@both
def test_two_tool_rounds_send_the_output_back_as_it_was(mock_http, stream):
    commentary = text("Let me check.", phase="commentary")
    replies(
        mock_http,
        reply(stream, reasoning(1), commentary, reasoning(4), call(1)),
        reply(stream, reasoning(2), call(2), call(3)),
        reply(stream, reasoning(3), text("done")),
    )
    chunks = []
    messages = [{"role": "system", "content": "sys"}, *HI]
    llm = openai(stream=stream, reasoning_effort="max", max_tokens=5000)
    result, context = run_exec(llm, messages, tools=[ECHO], on_chunk=chunks.append)

    assert result == context["assistant_message"] == "done"
    assert "".join(chunks) == ("Let me check.done" if stream else "")
    first, second, third = mock_http.bodies()
    assert str(mock_http.requests[0].url) == URL
    assert mock_http.requests[0].headers["authorization"] == "Bearer k"
    opening = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    assert first == {
        "model": "gpt-6.3-astra",
        "input": opening,
        "max_output_tokens": 5000,
        "reasoning": {"effort": "max"},
        "tools": [
            {"type": "function", "name": "echo", "description": "Echo.", "parameters": PARAMETERS, "strict": False}
        ],
        "tool_choice": "auto",
        "store": False,
        "stream": stream,
    }

    def output(n):
        return {"type": "function_call_output", "call_id": f"call_{n}", "output": f"t{n}"}

    round_1 = [reasoning(1), commentary, reasoning(4), call(1), output(1)]
    round_2 = [reasoning(2), call(2), call(3), output(2), output(3)]
    assert second == {**first, "input": opening + round_1}
    assert third == {**first, "input": opening + round_1 + round_2}
    # The conversation itself stays in Chat format
    assert [m["role"] for m in context["messages"]] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "tool",
    ]
    assert context["messages"][2]["tool_calls"][0]["function"] == {"name": "echo", "arguments": '{"text": "t1"}'}
    if not stream:
        assert context["openai_response"]["output"][0] == reasoning(3)


@both
def test_call_once_result(mock_http, stream):
    replies(mock_http, reply(stream, reasoning(1), call(1)), reply(stream, text("a", "b")))
    llm = openai(stream=stream)
    assert call_once(llm, tools=[ECHO]).model_dump() == {
        "content": "",
        "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "echo", "arguments": '{"text": "t1"}'}}
        ],
        "finish_reason": "tool_calls",
        "usage": {"input": 81, "output": 1035, "total": 1116, "cached": 64, "reasoning": 1024},
        "reasoning": {"source": [URL, "gpt-6.3-astra"], "data": [reasoning(1), call(1)]},
    }
    turn = call_once(llm)
    assert (turn.content, turn.tool_calls, turn.finish_reason) == ("ab", [], "stop")
    assert turn.reasoning["data"] == [text("a", "b")]


def test_output_is_rebuilt_for_another_model_or_api(mock_http):
    mock_http.handler = lambda _req: reply(False, text("ok"))

    def answer(value, **extra):
        return {"role": "assistant", "content": "a", "reasoning": value, **extra}

    messages = [
        answer({"source": [URL, "gpt-6.3-astra"], "data": [reasoning(1), text("a")]}),
        answer({"source": ["https://api.deepseek.com/chat/completions", "deepseek-flash"], "data": "thought"}),
        answer("ollama's own field", reasoning_content="raw text of another API"),
        *HI,
    ]
    before = json.dumps(messages)
    call_once(openai(), messages)
    call_once(openai("gpt-6.2-sol"), messages)
    same, other = (b["input"] for b in mock_http.bodies())
    plain = {"role": "assistant", "content": "a"}
    assert same == [reasoning(1), text("a"), plain, plain, *HI]
    assert other == [plain, plain, plain, *HI]
    assert json.dumps(messages) == before


def test_output_is_rebuilt_when_the_message_was_edited(mock_http):
    replies(mock_http, reply(False, reasoning(1), text("secret"), call(1), call(2)), *[reply(False, text("ok"))] * 3)
    llm = openai()
    turn = call_once(llm, tools=[ECHO])
    message = {"role": "assistant", "content": turn.content, "tool_calls": turn.tool_calls, "reasoning": turn.reasoning}
    call_once(llm, [message])
    call_once(llm, [{**message, "content": "[removed]"}])
    call_once(llm, [{**message, "tool_calls": turn.tool_calls[:1]}])

    def rebuilt(n):
        return {"type": "function_call", "call_id": f"call_{n}", **turn.tool_calls[n - 1]["function"]}

    _, unchanged, content, calls = (b["input"] for b in mock_http.bodies())
    assert unchanged == [reasoning(1), text("secret"), call(1), call(2)]
    assert content == [{"role": "assistant", "content": "[removed]"}, rebuilt(1), rebuilt(2)]
    assert calls == [{"role": "assistant", "content": "secret"}, rebuilt(1)]


def test_multimodal_input(mock_http):
    mock_http.handler = lambda _req: reply(False, text("ok"))
    image = "data:image/png;base64,AAAA"
    file = {"filename": "a.pdf", "file_data": "data:application/pdf;base64,AAAA"}
    content = [
        {"type": "text", "text": "look"},
        {"type": "image_url", "image_url": {"url": image}},
        {"type": "image_url", "image_url": {"url": "https://x.example/a.png", "detail": "low"}},
        {"type": "file", "file": file},
    ]
    assistant = {"role": "assistant", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}
    call_once(openai(), [{"role": "user", "content": content}, assistant])
    assert mock_http.bodies()[0]["input"] == [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "look"},
                {"type": "input_image", "image_url": image, "detail": "auto"},
                {"type": "input_image", "image_url": "https://x.example/a.png", "detail": "low"},
                {"type": "input_file", **file},
            ],
        },
        {"role": "assistant", "content": "ab"},
    ]


@both
@pytest.mark.parametrize(("reason", "finish"), [("max_output_tokens", "length"), ("content_filter", "content_filter")])
def test_incomplete(mock_http, stream, reason, finish):
    partial = text("half an ans", status="incomplete")
    mock_http.handler = lambda _req: reply(stream, partial, status="incomplete", reason=reason)
    turn = call_once(openai(stream=stream))
    assert (turn.content, turn.finish_reason, turn.usage["output"]) == ("half an ans", finish, 1035)


@both
def test_continued_after_truncation(mock_http, stream):
    """As Shuvi does it: leave out the calls, then join content and data of both parts."""
    cut = {**call(1), "arguments": '{"text": "t', "status": "incomplete"}
    half = text("Hel", status="incomplete")
    replies(
        mock_http,
        reply(stream, reasoning(1), half, cut, status="incomplete", reason="max_output_tokens"),
        reply(stream, reasoning(2), text("lo")),
        reply(stream, text("ok")),
    )
    llm = openai(stream=stream)
    first = call_once(llm, tools=[ECHO])
    assert (first.finish_reason, len(first.tool_calls)) == ("length", 1)
    message = {"role": "assistant", "content": first.content, "reasoning": first.reasoning}
    second = call_once(llm, [message])
    joined = {**second.reasoning, "data": first.reasoning["data"] + second.reasoning["data"]}
    call_once(llm, [{"role": "assistant", "content": first.content + second.content, "reasoning": joined}])
    _, continuing, after = (b["input"] for b in mock_http.bodies())
    assert continuing == [reasoning(1), half]
    assert after == [reasoning(1), half, reasoning(2), text("lo")]


@both
def test_truncated_tool_call_is_not_run(mock_http, stream):
    cut = {**call(1), "arguments": '{"text": "t', "status": "incomplete"}
    replies(mock_http, reply(stream, cut, status="incomplete", reason="max_output_tokens"))
    result, context = run_exec(openai(stream=stream), tools=[ECHO])
    assert result == ""
    assert context["messages"] == HI


def test_stream_keeps_text_sent_before_an_incomplete_response_without_output(mock_http):
    """The API reference shows response.incomplete with an empty output and null usage."""
    end = {"type": "response.incomplete", "response": body(status="incomplete", reason="max_output_tokens", usage=None)}
    mock_http.handler = lambda _req: sse(delta("In"), end)
    turn = call_once(openai(stream=True))
    assert (turn.content, turn.finish_reason, turn.usage["output"]) == ("In", "length", 0)


@both
def test_refusal_is_the_answer(mock_http, stream):
    mock_http.handler = lambda _req: reply(stream, REFUSAL)
    chunks = []
    turn = call_once(openai(stream=stream), on_chunk=chunks.append)
    assert turn.content == "I'm sorry, I cannot assist with that request."
    assert turn.finish_reason == "stop"
    assert "".join(chunks) == (turn.content if stream else "")


FAILURES = {
    "failed": lambda code: {
        "type": "response.failed",
        "response": body(status="failed", error={"code": code, "message": "Something went wrong"}, usage=None),
    },
    "error": lambda code: {"type": "error", "code": code, "message": "Something went wrong", "param": None},
}
every_failure = pytest.mark.parametrize("failure", FAILURES.values(), ids=FAILURES)


@every_failure
def test_stream_failure_before_text(mock_http, failure):
    llm = openai(stream=True)
    replies(mock_http, sse(failure("server_error")), sse(failure("rate_limit_exceeded")), sse(*events(text("ok"))))
    assert call_once(llm, on_chunk=print).content == "ok"

    replies(mock_http, sse(failure("invalid_prompt")))
    with pytest.raises(ResponseError, match="invalid_prompt: Something went wrong") as exc:
        call_once(llm)
    assert exc.value.code == "invalid_prompt"


@every_failure
@pytest.mark.parametrize("code", ["server_error", "invalid_prompt"])
def test_stream_failure_after_text(mock_http, failure, code):
    mock_http.handler = lambda _req: sse(delta("par"), delta("tial"), failure(code))
    chunks = []
    with pytest.raises(StreamInterruptedError) as exc:
        call_once(openai(stream=True), on_chunk=chunks.append)
    assert exc.value.partial_content == "partial"
    assert exc.value.cause.code == code
    assert chunks == ["par", "tial"]
    assert len(mock_http.requests) == 1


@pytest.mark.parametrize("error", [None, httpx.ReadError("dropped")], ids=["closed", "dropped"])
def test_stream_ending_without_a_final_event(mock_http, error):
    llm = openai(stream=True)
    replies(mock_http, sse(error=error), sse(*events(text("ok"))))
    assert call_once(llm, on_chunk=print).content == "ok"
    mock_http.handler = lambda _req: sse(delta("par"), error=error)
    with pytest.raises(StreamInterruptedError):
        call_once(llm, on_chunk=print)


def test_failed_response(mock_http):
    error = {"code": "server_error", "message": "The model failed to generate a response."}
    mock_http.handler = lambda _req: reply(False, status="failed", error=error, usage=None)
    with pytest.raises(ResponseError, match="The model failed"):
        call_once(openai())


def test_json_object_with_temperature_0(mock_http):
    """How HistoryTree uses it."""
    mock_http.handler = lambda _req: reply(False, text('{"a": 1}'))
    llm = create_text_provider("openai", model="gpt-4o-mini", api_key="k", temperature=0, max_tokens=4096)
    llm.response_format = {"type": "json_object"}
    messages = [{"role": "user", "content": "Return JSON"}]
    result, context = run_exec(llm, messages)
    assert result == context["parsed_response"] == {"a": 1}
    assert mock_http.bodies()[0] == {
        "model": "gpt-4o-mini",
        "input": messages,
        "temperature": 0,
        "max_output_tokens": 4096,
        "text": {"format": {"type": "json_object"}},
        "store": False,
        "stream": False,
    }


def test_json_schema_and_extra_params(mock_http):
    mock_http.handler = lambda _req: reply(False, text("{}"))
    llm = openai(
        extra_params={
            "text": {"verbosity": "low"},
            "tool_choice": {"type": "function", "function": {"name": "echo"}},
            "store": True,
        }
    )
    schema = {"name": "answer", "schema": {"type": "object"}, "strict": True}
    llm.response_format = {"type": "json_schema", "json_schema": schema}
    call_once(llm, tools=[ECHO])
    sent = mock_http.bodies()[0]
    assert sent["text"] == {"verbosity": "low", "format": {"type": "json_schema", **schema}}
    assert sent["tool_choice"] == {"type": "function", "name": "echo"}
    assert sent["store"] is False
    assert "response_format" not in sent


def test_only_given_options_are_sent(mock_http):
    mock_http.handler = lambda _req: reply(False, text("ok"))
    call_once(openai())
    assert mock_http.bodies()[0].keys() == {"model", "input", "store", "stream"}


def test_reasoning_effort_and_temperature():
    with pytest.raises(ValueError, match="temperature=1"):
        openai(temperature=0.5, reasoning_effort="xhigh")
    # GPT-5.x takes a temperature with reasoning turned off
    assert openai("gpt-5.4", temperature=0.5, reasoning_effort="none").temperature == 0.5
