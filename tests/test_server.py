import json

import pytest

pytest.importorskip("fastapi")
from fakes import local_client  # noqa: E402
from knowledge_graph import server as srv  # noqa: E402

TRIPLES = [
    {"subject": "james watt", "predicate": "refined", "object": "steam engine", "source": "Watt refined the steam engine.",
     "subject_type": "person", "object_type": "technology"},
    {"subject": "steam engine", "predicate": "powered", "object": "railways"},
    {"subject": "railways", "predicate": "connected", "object": "cities"},
    {"subject": "steam engine", "predicate": "is a", "object": "engine", "inferred": True, "method": "taxonomy"},
]
CFG = {"llm": {"model": "test-model", "base_url": "http://x"}, "visualization": {"name_communities": False}}


class FakeClient:
    def complete(self, user, system=None):
        return "Watt refined the steam engine, which powered railways.\nFacts used: [1, 2]"


@pytest.fixture
def client(tmp_path, monkeypatch):
    (tmp_path / "industrial.json").write_text(json.dumps(TRIPLES))
    (tmp_path / "notes.json").write_text(json.dumps({"not": "a graph"}))
    (tmp_path / "other.txt").write_text("ignored")
    from knowledge_graph.query import GraphChat
    monkeypatch.setattr(srv, "GraphChat", lambda triples, config: GraphChat(triples, config, client=FakeClient()))
    return local_client(srv.create_app(CFG, str(tmp_path)))


def test_library_lists_only_triple_files(client):
    html = client.get("/").text
    assert 'href="/graph/industrial"' in html and 'href="/graph/notes"' not in html and 'href="/graph/other"' not in html
    data = client.get("/api/graphs").json()
    assert data["graphs"][0]["name"] == "industrial" and data["graphs"][0]["nodes"] == 5
    assert data["graphs"][0]["inferred"] == 1


def test_graph_page_is_the_explorer_with_chat_enabled(client):
    html = client.get("/graph/industrial").text
    assert '"chatEndpoint": "/api/chat/industrial"' in html and '"libraryUrl": "/"' in html
    assert 'id="chat-form"' in html and "function askGraph" in html
    assert client.get("/graph/industrial").text == html  # cached render


def test_static_render_has_no_chat_endpoint(tmp_path):
    from knowledge_graph.visualization import visualize_knowledge_graph
    out = tmp_path / "static.html"
    visualize_knowledge_graph(TRIPLES, str(out))
    import re
    html = out.read_text(encoding="utf-8")
    data = json.loads(re.search(r"const KG = (\{.*?\});\n</script>", html, re.DOTALL).group(1).replace("<\\/", "</"))
    assert "chatEndpoint" not in data["meta"] and "libraryUrl" not in data["meta"]
    assert 'id="btn-chat" title="Ask questions about this graph (a)">Ask</button>' in html  # present but hidden


def test_unknown_and_unsafe_names_are_404(client):
    assert client.get("/graph/missing").status_code == 404
    assert client.get("/graph/..%2Fsecret").status_code == 404
    assert client.post("/api/chat/missing", json={"question": "x"}).status_code == 404


def test_chat_endpoint_answers_with_cited_facts_and_resets(client):
    res = client.post("/api/chat/industrial", json={"question": "How did James Watt affect railways?"})
    assert res.status_code == 200
    body = res.json()
    assert body["answer"].startswith("Watt refined")
    assert [f["predicate"] for f in body["facts"]] == ["refined", "powered"]
    assert client.post("/api/chat/industrial", json={"question": ""}).status_code == 400
    assert client.post("/api/chat/industrial/reset").json() == {"ok": True}


def test_store_rejects_traversal(tmp_path):
    store = srv.GraphStore(str(tmp_path), CFG)
    for bad in ("../x", "a/b", "", ".hidden"):
        with pytest.raises(KeyError):
            store.path_for(bad)


# ---- wave 11b: ingest in the browser ---------------------------------------- #
def _fake_pipeline(monkeypatch):
    import logging
    logging.getLogger("knowledge_graph").setLevel(logging.INFO)
    log = logging.getLogger("knowledge_graph.main")

    def fake_process(config, documents, debug=False, continue_on_error=False, run=None):
        log.info("PHASE 1: INITIAL TRIPLE EXTRACTION")
        log.info(f"Processing text in {len(documents)} chunks (size: 500 words, overlap: 50 words)")
        for i, _ in enumerate(documents, start=1):
            log.info(f"Chunk {i}: 2 triples")
        log.info("PHASE 3: RELATIONSHIP INFERENCE")
        if run:
            run.total = run.completed = len(documents)
            if run.callback:
                run.callback(run.snapshot())
        return [dict(t, document=name) for name, _ in documents for t in TRIPLES[:2]]
    monkeypatch.setattr(srv, "process_documents", fake_process)


def _wait(client, job_id, tries=100):
    import time
    for _ in range(tries):
        status = client.get(f"/api/jobs/{job_id}").json()
        if status["state"] in ("done", "error"):
            return status
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_ingest_pasted_text_creates_graph_files_and_reports_progress(client, tmp_path, monkeypatch):
    _fake_pipeline(monkeypatch)
    res = client.post("/api/ingest", data={"name": "My Notes!", "text": "Watt refined the steam engine."})
    assert res.status_code == 200
    body = res.json()
    assert body["name"] == "My Notes" and body["page_url"] == f"/jobs/{body['job_id']}"
    status = _wait(client, body["job_id"])
    assert status["state"] == "done" and status["phase"] == "done"
    assert status["chunks_total"] == 1 and status["chunks_done"] == 1
    assert status["graph_url"] == "/graph/My%20Notes"
    assert status["stats"]["nodes"] > 0 and "PHASE 1" in "\n".join(status["log"])
    assert (tmp_path / "My Notes.json").exists() and (tmp_path / "My Notes.html").exists()
    assert client.get("/graph/My%20Notes").status_code == 200
    assert client.get(f"/jobs/{body['job_id']}").status_code == 200
    assert any(g["name"] == "My Notes" for g in client.get("/api/graphs").json()["graphs"])


def test_ingest_uploads_use_format_readers_and_tag_documents(client, tmp_path, monkeypatch):
    _fake_pipeline(monkeypatch)
    files = [("files", ("a.md", b"# A\nAlpha text.", "text/markdown")), ("files", ("b.txt", b"Beta text.", "text/plain"))]
    res = client.post("/api/ingest", data={"name": "docs"}, files=files)
    assert res.status_code == 200
    status = _wait(client, res.json()["job_id"])
    assert status["state"] == "done" and status["documents"] == ["a.md", "b.txt"]
    triples = json.loads((tmp_path / "docs.json").read_text())
    assert {e["document"] for t in triples for e in t.get("evidence", [])} == {"a.md", "b.txt"}


def test_ingest_validation_errors(client, monkeypatch):
    _fake_pipeline(monkeypatch)
    assert client.post("/api/ingest", data={"name": "x"}).status_code == 400
    res = client.post("/api/ingest", data={"name": "x"}, files=[("files", ("evil.exe", b"MZ", "application/octet-stream"))])
    assert res.status_code == 400 and "Unsupported" in res.json()["detail"]
    assert client.get("/api/jobs/nope").status_code == 404


def test_ingest_names_are_unique_and_pipeline_errors_are_reported(client, tmp_path, monkeypatch):
    _fake_pipeline(monkeypatch)
    first = client.post("/api/ingest", data={"name": "industrial", "text": "x"}).json()
    _wait(client, first["job_id"])
    assert first["name"] == "industrial-2"  # industrial.json already existed

    def boom(config, documents, debug=False, continue_on_error=False, run=None):
        raise srv.LLMError("model unreachable")
    monkeypatch.setattr(srv, "process_documents", boom)
    failed = client.post("/api/ingest", data={"name": "bad", "text": "x"}).json()
    status = _wait(client, failed["job_id"])
    assert status["state"] == "error" and "model unreachable" in status["error"]
    assert not (tmp_path / "bad.json").exists()


def test_only_one_job_at_a_time(client, monkeypatch):
    import threading
    gate = threading.Event()

    def slow(config, documents, debug=False, continue_on_error=False, run=None):
        gate.wait(5)
        return TRIPLES[:2]
    monkeypatch.setattr(srv, "process_documents", slow)
    first = client.post("/api/ingest", data={"name": "slow", "text": "x"})
    assert first.status_code == 200
    assert client.post("/api/ingest", data={"name": "other", "text": "y"}).status_code == 409
    assert "being prepared" in client.get("/").text
    gate.set()
    _wait(client, first.json()["job_id"])


ARTICLE = ("<html><head><title>Marie  Curie – Example</title><style>p{color:red}</style></head><body>"
           "<nav><a href='/'>Home</a> <a href='/about'>About us and other links</a></nav>"
           "<main><h1>Marie Curie</h1><p>Marie Curie was born in Warsaw in 1867 &amp; moved to Paris in 1891.</p>"
           "<p>She discovered polonium<br>and radium with Pierre Curie, and won two Nobel Prizes for work on radioactivity.</p>"
           "<script>track()</script><form><button>Subscribe</button></form>"
           "<p>" + "Her notebooks are still radioactive. " * 6 + "</p></main>"
           "<footer>Copyright Example Media</footer></body></html>")


def test_a_web_page_is_read_as_its_article_text_without_navigation_or_scripts():
    from knowledge_graph.web import page_text
    title, text = page_text(ARTICLE)
    assert title == "Marie Curie – Example"
    assert text.startswith("Marie Curie\n") and "born in Warsaw in 1867 & moved to Paris" in text
    assert "She discovered polonium\nand radium with Pierre Curie" in text
    for unwanted in ("Home", "About us", "track()", "Subscribe", "Copyright", "color:red"):
        assert unwanted not in text
    # With no <main> or <article>, the whole body is used.
    assert "plain page text" in page_text("<body><div>plain page text</div></body>")[1]


def test_only_public_web_addresses_are_fetched(monkeypatch):
    import io
    from email.message import Message

    from knowledge_graph import web
    from knowledge_graph.main import InputError
    for bad in ("file:///etc/passwd", "ftp://example.com/a", "example.com/page", "http://127.0.0.1:8008/", "http://10.0.0.5/", "http://[::1]/"):
        with pytest.raises(InputError):
            web.check_url(bad)
    monkeypatch.setattr(web.socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("93.184.216.34", 443))])
    assert web.check_url(" https://example.com/curie ") == "https://example.com/curie"

    class Response(io.BytesIO):
        def __init__(self, body, kind):
            super().__init__(body)
            self.headers = Message()
            self.headers["Content-Type"] = kind

    class Opener:
        def __init__(self, body, kind="text/html; charset=utf-8"):
            self.body, self.kind = body, kind

        def open(self, request, timeout=None):
            return Response(self.body, self.kind)

    name, text = web.fetch_page("https://www.example.com/curie", opener=Opener(ARTICLE.encode()))
    assert name == "Marie Curie – Example (example.com)" and "radioactive" in text
    with pytest.raises(InputError, match="almost no readable text"):
        web.fetch_page("https://example.com/app", opener=Opener(b"<html><body><div id='root'></div><script>app()</script></body></html>"))
    with pytest.raises(InputError, match="application/pdf"):
        web.fetch_page("https://example.com/a.pdf", opener=Opener(b"%PDF", "application/pdf"))


def test_the_library_adds_a_web_page_as_a_document(client, monkeypatch):
    from knowledge_graph import web
    monkeypatch.setattr(web, "fetch_page", lambda url: ("Marie Curie (example.com)", "Marie Curie was born in Warsaw. " * 10))
    plan = client.post("/api/ingest", data={"name": "Curie", "url": "https://example.com/curie", "dry_run": "true"})
    assert plan.status_code == 200 and plan.json()["diff"]["added"] == ["Marie Curie (example.com)"]
    monkeypatch.setattr(web, "fetch_page", lambda url: (_ for _ in ()).throw(web.InputError("Could not find the site nowhere.invalid")))
    refused = client.post("/api/ingest", data={"name": "Curie", "url": "https://nowhere.invalid/", "dry_run": "true"})
    assert refused.status_code == 400 and "Could not find the site" in refused.json()["detail"]


def test_chat_can_be_streamed_as_it_is_written(client, monkeypatch):
    class Streaming(FakeClient):
        def stream(self, user, system=None):
            yield from ("Watt refined ", "the steam engine [1].", "\nFacts used: [1]")

    from knowledge_graph.query import GraphChat
    monkeypatch.setattr(srv, "GraphChat", lambda triples, config: GraphChat(triples, config, client=Streaming()))
    res = client.post("/api/chat/industrial/stream", json={"question": "What did Watt do?", "session": "s1"})
    assert res.status_code == 200
    events = [json.loads(line) for line in res.text.splitlines() if line.strip()]
    assert [e["type"] for e in events] == ["context", "delta", "delta", "delta", "done"]
    assert events[0]["numbered"]["1"] and events[0]["facts_considered"] >= 1
    assert "".join(e["text"] for e in events[1:4]).startswith("Watt refined the steam engine [1].")
    result = events[-1]["result"]
    assert result["answer"] == "Watt refined the steam engine [1]." and result["citation_status"] == "linked"
    assert result["citations"]["1"]["id"] == events[0]["numbered"]["1"]
    # A client that cannot stream still answers, as one piece.
    plain = [json.loads(line) for line in client.post("/api/chat/industrial/stream", json={"question": "And railways?", "session": "s2"}).text.splitlines()]
    assert plain[-1]["type"] == "done" and plain[-2]["type"] == "delta"
    assert client.post("/api/chat/industrial/stream", json={"question": " "}).status_code == 400
    assert client.post("/api/chat/nope/stream", json={"question": "x"}).status_code == 404


def test_a_model_error_while_streaming_is_reported_in_the_stream(client, monkeypatch):
    from knowledge_graph.llm import LLMError
    from knowledge_graph.query import GraphChat

    class Failing(FakeClient):
        def stream(self, user, system=None):
            yield "Watt "
            raise LLMError("the model went away")

    monkeypatch.setattr(srv, "GraphChat", lambda triples, config: GraphChat(triples, config, client=Failing()))
    events = [json.loads(line) for line in client.post("/api/chat/industrial/stream", json={"question": "Watt?"}).text.splitlines()]
    assert events[-1] == {"type": "error", "error": "the model went away"}


def test_a_web_page_loses_its_reference_sections_and_keeps_paragraphs_whole():
    from knowledge_graph.web import page_text
    html = """<html><head><title>Ada</title></head><body><main>
      <h1>Ada Lovelace</h1>
      <p>Ada Lovelace was an English
         mathematician and writer.</p>
      <h2>Work</h2><p>She wrote notes on the Analytical Engine. These words pad the page so it is long enough to count.</p>
      <pre>line one
line two</pre>
      <h2>See also</h2><ul><li>Timeline of women in science</li></ul>
      <h3>Lists</h3><p>A list nested under see also.</p>
      <h2>Legacy</h2><p>Ada Lovelace Day is held in October.</p>
      <h2><span>References</span></h2><ol><li>Uglow, Jenny (2018), Stepping Out of Byron's Shadow.</li></ol>
      <h2>7. Further reading</h2><p>Works by Ada Lovelace at Open Library</p>
      <div class="printfooter">Retrieved from "https://example.org/Ada"</div>
    </main></body></html>"""
    _, text = page_text(html)
    assert "Ada Lovelace was an English mathematician and writer." in text  # one line, not split where the HTML wrapped
    assert "line one\nline two" in text                                      # preformatted text keeps its lines
    assert "Ada Lovelace Day is held in October." in text                    # a later section is still read
    for gone in ("See also", "Timeline of women", "nested under see also", "References", "Uglow", "Further reading",
                 "Open Library", "Retrieved from"):
        assert gone not in text


def test_requests_that_name_another_host_are_refused(tmp_path):
    from fastapi.testclient import TestClient
    (tmp_path / "industrial.json").write_text(json.dumps(TRIPLES))
    app = srv.create_app(CFG, str(tmp_path), allowed_hosts=["127.0.0.1", "graphs.example"])
    evil = TestClient(app, base_url="http://attacker.example:8008")  # a page whose domain points at 127.0.0.1
    for reply in (evil.get("/api/graphs"), evil.get("/graph/industrial"),
                  evil.post("/api/chat/industrial", json={"question": "x"}, headers={"Origin": "http://attacker.example:8008"})):
        assert reply.status_code == 403 and "Watt" not in reply.text and "watt" not in reply.text
    for host in ("localhost:8008", "127.0.0.1:8008", "[::1]:8008", "192.168.1.20:8008", "graphs.example", "LOCALHOST"):
        assert srv.host_allowed(host, ["graphs.example"]), host
    for host in ("", None, "attacker.example", "localhost.attacker.example", "127.0.0.1.attacker.example", "graphs.example.attacker.example"):
        assert not srv.host_allowed(host, ["graphs.example"]), host


def test_a_menu_with_unclosed_list_items_does_not_swallow_the_page():
    from knowledge_graph.web import page_text
    body = "The engine is small and is used in phones, browsers and aircraft. " * 6
    page = """<html><head><title>T</title></head><body>
      <div class="menu"><ul><li><a href=x>MENUITEM</a><li><a href=y>MENUITEM</a><p>MENUITEM</ul></div>
      <ul><li class="nav">MENUITEM<li>First kept item<li class="nav">MENUITEM</ul>
      <p class="promo">MENUITEM<h2>Uses</h2><p>BODY</p><p>LAST PARAGRAPH</body></html>""".replace("BODY", body)
    _, text = page_text(page)
    assert "MENUITEM" not in text
    for kept in ("First kept item", "Uses", "phones, browsers and aircraft", "LAST PARAGRAPH"):
        assert kept in text
