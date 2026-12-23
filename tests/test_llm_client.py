
import pytest
import requests

from fakes import FakeResponse, FakeSession, completion
from knowledge_graph.llm import (
    LLMClient,
    LLMEmptyResponseError,
    LLMRequestError,
    LLMTruncatedError,
    call_llm,
)


def make_client(script, **kwargs):
    session = FakeSession(script)
    client = LLMClient(model="m", base_url="http://x/v1/chat/completions", api_key="k",
                       _session=session, _sleep=lambda s: None, **kwargs)
    return client, session


def test_happy_path_returns_content_and_sends_expected_payload():
    client, session = make_client([completion("[]")])
    assert client.complete("user", "system") == "[]"
    call = session.calls[0]
    assert call["headers"]["Authorization"] == "Bearer k"
    assert call["json"]["messages"] == [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "user"},
    ]
    assert call["json"]["max_tokens"] == client.max_tokens
    assert call["timeout"] == client.timeout


def test_reasoning_exhausted_budget_raises_truncated_with_helpful_message():
    client, _ = make_client([completion("", finish_reason="length", reasoning="x" * 40000,
                                        completion_tokens=8192)])
    with pytest.raises(LLMTruncatedError) as exc:
        client.complete("u")
    msg = str(exc.value)
    assert "finish_reason='length'" in msg
    assert "hidden reasoning" in msg
    assert "max_tokens" in msg


def test_partial_content_with_length_is_truncated_unless_allowed():
    client, _ = make_client([completion('[{"subject": "a"', finish_reason="length"),
                             completion('[{"subject": "a"', finish_reason="length")])
    with pytest.raises(LLMTruncatedError):
        client.complete("u")
    assert client.complete("u", allow_truncated=True) == '[{"subject": "a"'


def test_empty_content_raises_empty_error():
    client, _ = make_client([completion("   ")])
    with pytest.raises(LLMEmptyResponseError):
        client.complete("u")


def test_switches_to_max_completion_tokens_on_400_and_remembers():
    err = FakeResponse(400, {"error": {"message": "Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens' instead."}})
    client, session = make_client([err, completion("ok"), completion("ok2")])
    assert client.complete("u") == "ok"
    assert "max_completion_tokens" in session.calls[1]["json"]
    assert "max_tokens" not in session.calls[1]["json"]
    assert client.complete("u") == "ok2"
    assert "max_completion_tokens" in session.calls[2]["json"]
    assert len(session.calls) == 3


def test_retries_on_5xx_then_succeeds():
    client, session = make_client([FakeResponse(503, text="busy"), FakeResponse(429, text="slow", headers={"Retry-After": "0"}),
                                   completion("fine")])
    assert client.complete("u") == "fine"
    assert len(session.calls) == 3


def test_gives_up_after_max_retries():
    client, session = make_client([FakeResponse(500, text="boom")] * 3, max_retries=2)
    with pytest.raises(LLMRequestError) as exc:
        client.complete("u")
    assert "HTTP 500" in str(exc.value)
    assert len(session.calls) == 3


def test_retries_on_connection_error():
    client, session = make_client([requests.ConnectionError("refused"), completion("ok")])
    assert client.complete("u") == "ok"
    assert len(session.calls) == 2


def test_non_retryable_4xx_raises_immediately():
    client, session = make_client([FakeResponse(401, text="bad key")])
    with pytest.raises(LLMRequestError):
        client.complete("u")
    assert len(session.calls) == 1


def test_content_parts_are_joined():
    body = {"choices": [{"message": {"content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
                         "finish_reason": "stop"}]}
    client, _ = make_client([FakeResponse(200, body)])
    assert client.complete("u") == "ab"


def test_optional_knobs_are_sent():
    client, session = make_client([completion("ok")], json_mode=True, reasoning_effort="low",
                                  extra_body={"think": False}, temperature=None,
                                  extra_headers={"X-Test": "1"})
    client.complete("u")
    payload = session.calls[0]["json"]
    assert payload["response_format"] == {"type": "json_object"}
    assert payload["reasoning_effort"] == "low"
    assert payload["think"] is False
    assert "temperature" not in payload
    assert session.calls[0]["headers"]["X-Test"] == "1"


def test_from_config_reads_llm_table_and_env_key(monkeypatch):
    monkeypatch.setenv("MY_KEY", "secret")
    client = LLMClient.from_config({"llm": {"model": "m", "base_url": "http://x", "api_key": "env:MY_KEY",
                                            "max_tokens": 123, "timeout": 5, "token_param": "max_completion_tokens"}})
    assert client.api_key == "secret"
    assert client.max_tokens == 123
    assert client.timeout == 5
    assert client._resolved_token_param == "max_completion_tokens"


def test_from_config_requires_model_and_base_url():
    with pytest.raises(ValueError):
        LLMClient.from_config({"llm": {"model": "m"}})


def test_call_llm_compat_wrapper(monkeypatch):
    monkeypatch.setattr(requests, "Session", lambda: FakeSession([completion("legacy")]))
    assert call_llm("m", "u", "k", "s", 10, 0.1, "http://x") == "legacy"


def test_a_reply_can_be_read_as_it_is_written():
    from fakes import FakeStream
    reply = FakeStream(["Watt ", "refined ", "the engine."], reasoning=["thinking..."])
    client, session = make_client([reply])
    assert list(client.stream("user", "system")) == ["Watt ", "refined ", "the engine."]
    assert session.calls[0]["json"]["stream"] is True and reply.closed
    assert client.usage["completion_tokens"] == 3
    # A server that ignores "stream" and answers with one JSON reply still works.
    client, _ = make_client([completion("All at once.")])
    assert list(client.stream("user")) == ["All at once."]
    # Only hidden reasoning and no text is an empty reply, and an HTTP error is reported.
    client, _ = make_client([FakeStream([], reasoning=["thinking..."])])
    with pytest.raises(LLMEmptyResponseError, match="max_tokens"):
        list(client.stream("user"))
    client, _ = make_client([FakeResponse(500, text="boom")])
    with pytest.raises(LLMRequestError, match="HTTP 500"):
        list(client.stream("user"))


def test_a_server_that_refuses_the_temperature_is_asked_again_without_it():
    err = FakeResponse(400, {"error": {"message": "temperature: only the default value is supported for this model"}})
    client, session = make_client([err, completion("ok"), completion("ok2")], temperature=0.2)
    assert client.complete("u") == "ok"
    assert session.calls[0]["json"]["temperature"] == 0.2 and "temperature" not in session.calls[1]["json"]
    assert client.complete("again") == "ok2" and "temperature" not in session.calls[2]["json"]  # remembered
    client, session = make_client([err, err], temperature=0.2)  # still refused: reported, not repeated forever
    with pytest.raises(LLMRequestError, match="temperature"):
        client.complete("u")
    assert len(session.calls) == 2


def test_requests_in_flight_together_all_recover_from_a_refused_temperature():
    # Chunks are sent in parallel: both requests carry the temperature before either refusal arrives.
    import threading
    from concurrent.futures import ThreadPoolExecutor
    together = threading.Barrier(2, timeout=5)

    class Server:
        def post(self, url, json=None, **kwargs):
            if "temperature" in json:
                together.wait()
                return FakeResponse(400, {"error": {"message": "`temperature` is deprecated for this model."}})
            return completion("ok")

    client = LLMClient(model="m", base_url="http://x", temperature=0.2, _session=Server(), _sleep=lambda s: None)
    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(client.complete, ["first chunk", "second chunk"])) == ["ok", "ok"]


def test_a_temperature_set_in_extra_body_is_reported_not_retried_forever():
    err = FakeResponse(400, {"error": {"message": "`temperature` is deprecated for this model."}})
    client, session = make_client([err, err, err], temperature=0.2, extra_body={"temperature": 0.5})
    with pytest.raises(LLMRequestError, match="temperature"):
        client.complete("u")
    assert len(session.calls) == 1
