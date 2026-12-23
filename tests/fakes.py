"""Shared test doubles for the LLM client (importable via conftest's sys.path)."""
import json


class FakeResponse:
    def __init__(self, status_code=200, body=None, text=None, headers=None):
        self.status_code = status_code
        self._body = body
        self.text = text if text is not None else (json.dumps(body) if body is not None else "")
        self.headers = headers or {}

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body


class FakeSession:
    """Records requests and replays a scripted list of responses/exceptions."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def post(self, url, headers=None, json=None, timeout=None, stream=False):
        self.calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def completion(content, finish_reason="stop", reasoning=None, completion_tokens=10):
    message = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning"] = reasoning
    return FakeResponse(200, {
        "choices": [{"message": message, "finish_reason": finish_reason}],
        "usage": {"completion_tokens": completion_tokens},
    })


class FakeStream(FakeResponse):
    """A server-sent-events reply: one ``data:`` line per piece, as OpenAI-compatible servers send."""

    def __init__(self, pieces, reasoning=()):
        super().__init__(200, headers={"Content-Type": "text/event-stream; charset=utf-8"})
        events = [{"choices": [{"delta": {"reasoning": r}}]} for r in reasoning]
        events += [{"choices": [{"delta": {"content": p}}]} for p in pieces]
        events.append({"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"completion_tokens": len(pieces)}})
        self.lines = [b": keep-alive", b""] + [("data: " + json.dumps(e)).encode() for e in events] + [b"data: [DONE]"]
        self.closed = False

    def iter_lines(self):
        yield from self.lines

    def close(self):
        self.closed = True


def local_client(app):
    """A test client that addresses the server the way a browser on this machine does."""
    from fastapi.testclient import TestClient
    return TestClient(app, base_url="http://localhost")
